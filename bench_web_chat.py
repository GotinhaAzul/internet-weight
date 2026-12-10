"""Measure cold startup and real streaming chat without persisting model weights."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from serve_web_chat import MAPLE_ALIAS, MAPLE_SIZE, E2B_ALIAS
from web_gguf import E2B_Q4_BYTES

ROOT=Path(__file__).resolve().parent
HTTP=build_opener(ProxyHandler({}))
RSS_LIMIT=4_500_000_000
PROMPT=("Você está revisando um serviço Go que recebe tarefas por HTTP. Um deploy encerra o processo "
        "enquanto há trabalhos aguardando. Explique em português um desenho simples para não perder tarefas, "
        "diferenciando responder 202 de concluir o trabalho. Use três passos e dê um exemplo curto.")
FOLLOWUP=("Agora imagine que o worker concluiu a operação externa, mas caiu antes de marcar a tarefa como concluída. "
          "Explique a diferença entre detectar uma duplicata e garantir idempotência; escreva exemplos concretos.")


def get_json(url):
    with HTTP.open(url,timeout=2) as f:
        return json.load(f)


def stream(base,messages,limit,path,model=E2B_ALIAS):
    body={"model":model,"messages":messages,"stream":True,"stream_options":{"include_usage":True},
          "temperature":0,"max_tokens":limit}
    req=Request(base+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    begin=monotonic()
    first=timing=usage=None
    text=[]
    times=[]
    drained=False
    with path.open("w",buffering=1) as log, HTTP.open(req,timeout=180) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            val=line[5:].strip()
            if val==b"[DONE]":
                drained=True
                break
            obj=json.loads(val)
            elapsed=monotonic()-begin
            log.write(json.dumps({"elapsed_s":elapsed,"sse":obj},ensure_ascii=False)+"\n")
            if obj.get("error"):
                raise ValueError(obj["error"])
            usage=obj.get("usage") or usage
            timing=obj.get("timings") or timing
            for item in obj.get("choices",[]):
                content=item.get("delta",{}).get("content")
                if content:
                    first=elapsed if first is None else first
                    text.append(content)
                    times.append(elapsed)
    if not drained or first is None or not usage:
        raise ValueError("incomplete streaming response or no token usage")
    return {"text":"".join(text),"client_ttft_s":first,"client_total_s":monotonic()-begin,
            "input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"],
            "llama_timings":timing,"sse_content_chunk_count":len(times),
            "sse_interchunk_s":[b-a for a,b in zip(times,times[1:])]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--backend",required=True)
    p.add_argument("--profile",choices=("gemma-e2b-q4","gemma-26b-maple"),default="gemma-e2b-q4")
    p.add_argument("--ranges",type=int)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--tokens",type=int,default=64,choices=range(1,513))
    a=p.parse_args()
    maple=a.profile=="gemma-26b-maple"
    model=MAPLE_ALIAS if maple else E2B_ALIAS
    size=MAPLE_SIZE if maple else E2B_Q4_BYTES
    ranges=a.ranges if a.ranges is not None else (10 if maple else 4)
    budget=5_500_000_000 if maple else RSS_LIMIT
    parent_rss=int(next(x.split()[1] for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmRSS:")))*1024
    out=a.output.resolve()
    if out==ROOT or not out.is_relative_to(ROOT):
        p.error("output must be inside the project")
    out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1",0))
        port=reservation.getsockname()[1]
    base=f"http://127.0.0.1:{port}"
    cmd=[sys.executable,str(ROOT/"serve_web_chat.py"),"--backend",a.backend,"--port",str(port),
         "--threads",str(a.threads),"--ranges",str(ranges),"--profile",a.profile]
    (out/"command.json").write_text(json.dumps({"server":cmd,"prompts":[PROMPT,FOLLOWUP],"max_new_tokens":a.tokens},ensure_ascii=False,indent=2)+"\n")
    report={"peak_rss_bytes":0,"swap_bytes":0,"process_limit_bytes":budget,"peak_budgeted_bytes":0,"model":model,"requests":[]}
    stop=Event()
    started=monotonic()

    def watch(child):
        stat=Path(f"/proc/{child.pid}/status")
        with (out/"memory.jsonl").open("w",buffering=1) as log:
            last=-1
            while not stop.is_set():
                try:
                    data={l.split(":")[0]:int(l.split()[1])*1024 for l in stat.read_text().splitlines()
                          if l.startswith(("VmHWM:","VmRSS:","VmSwap:","RssAnon:","RssFile:"))}
                except (OSError,IndexError,ValueError):
                    break
                t=monotonic()-started
                report["peak_rss_bytes"]=max(report["peak_rss_bytes"],data.get("VmHWM",0))
                report["swap_bytes"]=max(report["swap_bytes"],data.get("VmSwap",0))
                # Include not-yet-mapped memfd bytes without double-counting
                # shared resident pages. Account for all weights from t=0.
                estimate=size+data.get("RssAnon",0)+data.get("RssFile",0)+parent_rss
                report["peak_budgeted_bytes"]=max(report["peak_budgeted_bytes"], estimate)
                if t-last>=.5:
                    log.write(json.dumps(dict(seconds=t,estimated_ram_bytes=estimate,**data))+"\n")
                    last=t
                if (estimate if maple else report["peak_rss_bytes"])>budget or report["swap_bytes"]:
                    report["guard_stopped"]=True
                    child.kill()
                    break
                stop.wait(.05)

    logpath=out/"server.log"
    with logpath.open("wb") as log:
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log)
        sweeper=Thread(target=watch,args=(child,),daemon=True)
        sweeper.start()
        try:
            while monotonic()-started<500 and child.poll() is None:
                try:
                    if get_json(base+"/health").get("status")=="ok":
                        break
                except (OSError,URLError):
                    pass
                sleep(.25)
            else:
                raise RuntimeError("server did not become ready")
            report["startup_ready_s"]=monotonic()-started
            fd_root=Path(f"/proc/{child.pid}/fd")
            report["memfd_open"]=any("memfd:internet-weight-gguf" in os.readlink(p) for p in fd_root.iterdir() if p.exists())
            if not report["memfd_open"]:
                raise ValueError("the inference process did not retain the weights memfd")
            listing=get_json(base+"/v1/models")
            if not any(m.get("id")==model for m in listing.get("data",[])):
                raise ValueError("unexpected API model identifier")
            report["model_listing"]=listing
            timeline=[{"role":"user","content":PROMPT}]
            for n in (1,2):
                request_offset=monotonic()-started
                item=stream(base,timeline,a.tokens,out/f"response-{n}.jsonl",model)
                item["session_start_offset_s"]=request_offset
                report["requests"].append(item)
                print(json.dumps(item,ensure_ascii=False),flush=True)
                timeline += [{"role":"assistant","content":item["text"]},{"role":"user","content":FOLLOWUP}]
            sanity=stream(base,[{"role":"user","content":"Calcule 2 + 2. Responda somente com o número, sem texto."}],8,out/"response-sanity.jsonl",model)
            report["sanity"]=sanity
            if sanity["text"].strip().strip(".$")!="4":
                raise ValueError("arithmetic sanity did not match expected answer")
            report["verified"]=True
        except (OSError,ValueError,RuntimeError) as exc:
            report["verified"]=False
            report["error"]=str(exc)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            stop.set()
            sweeper.join()
    report["server_exit_code"]=child.returncode
    event=next((json.loads(line) for line in logpath.read_text(errors="replace").splitlines()
                if line.startswith('{"iw_event": "download_ready"')),None)
    report["weights_staging"]=event
    report["checkpoint_files"]=[str(p.relative_to(out)) for p in out.rglob("*.gguf")]
    if report.get("guard_stopped") or report["checkpoint_files"] or not event:
        report["verified"]=False
    (out/"measurements.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"verified":report["verified"],"error":report.get("error"),"peak":report["peak_rss_bytes"]}),flush=True)
    return 0 if report["verified"] else 1


if __name__=="__main__":
    sys.exit(main())
