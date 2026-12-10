"""Benchmark a persistent Gemma HTTP server; Linux only, no weights on disk."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener

PROJECT=Path(__file__).resolve().parent
OPENER=build_opener(ProxyHandler({}))
HOST_BYTES, RESERVED_BYTES=6_000_000_000,1_500_000_000
RSS_LIMIT=HOST_BYTES-RESERVED_BYTES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path,help="new output directory under the project")
    p.add_argument("--prompt",default="Hello")
    p.add_argument("--tokens",type=int,default=2)
    p.add_argument("--requests",type=int,default=2)
    p.add_argument("--chat",action="store_true")
    p.add_argument("--timeout",type=int,default=900,help="seconds of client socket inactivity")
    a=p.parse_args()
    if not sys.platform.startswith("linux"):
        p.error("Linux is required for VmHWM/VmSwap measurements")
    if not 1<=a.tokens<=32 or a.requests<2 or a.timeout<1:
        p.error("need 1..32 tokens, at least two requests and a positive timeout")
    out=a.result.resolve()
    if out==PROJECT or not out.is_relative_to(PROJECT):
        p.error("results must stay inside the project")
    out.mkdir(parents=True,exist_ok=False)
    for d in (".tmp",".hf",".cache"):
        (PROJECT/d).mkdir(exist_ok=True)
    env={**os.environ,"TMPDIR":str(PROJECT/".tmp"),"XDG_CACHE_HOME":str(PROJECT/".cache"),
         "HF_HOME":str(PROJECT/".hf"),"OMP_NUM_THREADS":"4","PYTHONDONTWRITEBYTECODE":"1"}
    cmd=[sys.executable,"-u",str(PROJECT/"serve_moe.py"),"--port","0",
         "--trace-jsonl",str(out/"trace.jsonl")]
    request={"prompt":a.prompt,"raw_prompt":not a.chat,"max_new_tokens":a.tokens,"stream":True}
    (out/"command.json").write_text(json.dumps({"server":cmd,"request":request,"count":a.requests},indent=2)+"\n")
    start=monotonic()
    stop=Event()
    report={"budget_bytes":HOST_BYTES,"reserve_for_os_bytes":RESERVED_BYTES,"process_rss_limit_bytes":RSS_LIMIT,
            "observed_peak_rss_bytes":0,"observed_peak_swap_bytes":0,"guard_stopped":False,
            "requests":[]}
    errpath=out/"server.log"

    def monitor(proc):
        stat=Path(f"/proc/{proc.pid}/status")
        with (out/"memory.jsonl").open("w",buffering=1) as f:
            last=-1
            while not stop.is_set():
                try:
                    lines=stat.read_text().splitlines()
                except OSError:
                    break
                data={v.split(":")[0]:int(v.split()[1])*1024 for v in lines
                      if v.startswith(("VmHWM:","VmRSS:","VmSwap:"))}
                peak=max(data.get("VmHWM",0),data.get("VmRSS",0))
                swap=data.get("VmSwap",0)
                report["observed_peak_rss_bytes"]=max(report["observed_peak_rss_bytes"],peak)
                report["observed_peak_swap_bytes"]=max(report["observed_peak_swap_bytes"],swap)
                age=monotonic()-start
                if age-last>=1:
                    f.write(json.dumps(dict(seconds=age,**data))+"\n")
                    last=age
                if peak>RSS_LIMIT or swap>0:
                    report["guard_stopped"]=True
                    proc.kill()
                    break
                stop.wait(.1)

    with errpath.open("wb") as err:
        server=subprocess.Popen(cmd,cwd=PROJECT,env=env,stdout=err,stderr=err)
        watcher=Thread(target=monitor,args=(server,),daemon=True)
        watcher.start()
        try:
            ready=None
            while monotonic()-start<150 and server.poll() is None:
                for line in errpath.read_text().splitlines():
                    if line.startswith('{"event": "ready"'):
                        ready=json.loads(line)
                        break
                if ready:
                    break
                sleep(.25)
            if ready is None:
                raise RuntimeError("server did not become ready")
            base=f"http://127.0.0.1:{ready['port']}"
            report["startup"]=ready["startup"]
            report["server_pid"]=server.pid
            for i in range(1,a.requests+1):
                with OPENER.open(base+"/health",timeout=10) as f:
                    health=json.load(f)
                if health["pid"]!=server.pid or not health["ready"]:
                    raise RuntimeError("the persistent process is no longer ready")
                with (out/f"response-{i}.jsonl").open("w",buffering=1) as f:
                    req=Request(base+"/generate",data=json.dumps(request).encode(),
                                headers={"Content-Type":"application/json"})
                    begin=monotonic()
                    first_client=None
                    final=None
                    with OPENER.open(req,timeout=a.timeout) as response:
                        for line in response:
                            item=json.loads(line)
                            if first_client is None and item["event"]=="token":
                                first_client=monotonic()-begin
                            f.write(line.decode())
                            if item["event"]=="done":
                                final=item
                                break
                            if item["event"]=="error":
                                raise RuntimeError(item["error"])
                if final is None or final["request_id"]!=i or first_client is None:
                    raise RuntimeError("incomplete request")
                if final["output_tokens"] != a.tokens:
                    raise RuntimeError("generation ended before the requested sample length")
                final["client_ttft_s"]=first_client
                final["client_total_s"]=monotonic()-begin
                report["requests"].append(final)
                (out/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
                print(json.dumps(final),flush=True)
            ref=report["requests"][0]
            if any(r["token_ids"]!=ref["token_ids"] for r in report["requests"]):
                raise RuntimeError("deterministic repeated prompts produced different tokens")
            if not all(r["cache_hit_bytes"]["projection"]>ref["cache_hit_bytes"]["projection"]
                       for r in report["requests"][1:]):
                raise RuntimeError("no evidence that the projection cache persisted")
            report["verified"]=True
        except (OSError,ValueError,RuntimeError) as exc:
            report["verified"]=False
            report["error"]=str(exc)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            stop.set()
            watcher.join()
    report["server_returncode"]=server.returncode
    report["checkpoint_files_in_run"]=list(str(p.relative_to(out)) for p in out.glob("**/*.safetensors"))
    last_peaks=[r["process_peak_rss_bytes"] for r in report["requests"]]
    report["observed_peak_rss_bytes"]=max([report["observed_peak_rss_bytes"],*last_peaks])
    if (report["guard_stopped"] or report["observed_peak_rss_bytes"]>RSS_LIMIT
            or report["observed_peak_swap_bytes"] or report["checkpoint_files_in_run"]):
        report["verified"]=False
    (out/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"verified":report["verified"],"error":report.get("error"),
                      "peak_rss_bytes":report["observed_peak_rss_bytes"]}),flush=True)
    return 0 if report["verified"] else 1


if __name__=="__main__":
    sys.exit(main())
