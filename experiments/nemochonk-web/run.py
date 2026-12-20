"""NemoChonk Nano: exact HTTP ranges, sparse RAM-backed GGUF, one CPU slot."""
import argparse
import ctypes as C
import fcntl
import os
import re
import socket
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from weights import ExactRanges, M, SOURCES, index, plan, source
from run_sparse_qwen import available, emit, proc, receive
from retention import NanoPager

MIN_FREE = 850*M
BUILD = "build 13554, commit 765f2807b"

def route_ids(rec, routes, max_rows):
    if len(rec)!=72:
        raise ValueError("expected a complete 72-byte route message")
    layer,rows=struct.unpack_from("<II",rec)
    ids=[i for i in range(512) if rec[8+i//8] & (1 << (i%8))]
    # The native hook verifies ten distinct IDs per row before OR-ing its mask.
    if layer not in routes or not 1<=rows<=max_rows or not 10<=len(ids)<=min(512,10*rows):
        raise ValueError(f"unexpected route message: {layer=} {rows=} {len(ids)=}")
    return layer,rows,ids

def checked_batch_cache(routes, batch, cache):
    # A prompt may select ten different experts per row, even if a test trace did not.
    worst=min(512,10*batch)*max(sum(n for _,n,*_ in bank) for bank in routes.values())
    if worst>cache:
        raise ValueError(f"prefill batch needs a cache of at least {(worst+M-1)//M} MiB")


def backend_counts(log):
    prompt=re.search(r"common_perf_print:\s+prompt eval time\s*=\s*([0-9.]+) ms /\s*(\d+) tokens?\b", log)
    decode=re.search(r"common_perf_print:\s+eval time\s*=\s*([0-9.]+) ms /\s*(\d+) runs?\b", log)
    if not prompt or not decode:
        raise ValueError("missing pinned backend performance counters")
    return int(prompt[2]),int(decode[2]),float(prompt[1])/1000,float(decode[1])/1000


def checked_graph_rows(log, passes):
    shapes={tuple(v) for v in passes.values()}
    if len(shapes)!=1:
        raise ValueError("routed layers did not report the same graph shapes")
    shape=shapes.pop()
    p,d,_,_=backend_counts(log)
    cut=len(shape)-d
    if cut<1 or p<1 or sum(shape[:cut])!=p or shape[cut:]!=(1,)*d:
        raise ValueError(f"route shapes {shape} disagree with backend: {p} prompt, {d} decode")
    return shape


def check_swap():
    if len(Path("/proc/swaps").read_text().splitlines())!=1:
        raise ValueError("swap must be disabled")


def sampler(fd, cap):
    peak=[0,0]
    def sample(pid=None):
        alloc=os.fstat(fd).st_blocks*512
        used=alloc+proc(os.getpid())
        if pid is not None:
            used+=proc(pid)
        peak[0]=max(peak[0],used)
        peak[1]=max(peak[1],alloc)
        host=available()
        if used>cap or host<MIN_FREE:
            raise MemoryError(f"RAM guard: {used} accounted, {host} host bytes available")
    return sample, peak


class Budget:
    def __init__(self, limit):
        self.limit=limit
        self.count=[0,0]
        self.reserved=0
        self.lock=threading.Lock()

    def measured(self, remote):
        def get(lo,hi):
            with self.lock:
                if self.reserved+hi-lo>self.limit:
                    raise ValueError("planned successful response bodies would exceed --max-http-mib")
                self.reserved+=hi-lo
            raw=remote(lo,hi)
            with self.lock:
                self.count[0]+=len(raw)
                self.count[1]+=1
            return raw
        return get


def complete(a,back,hook,fd,out,routes,pager,budget,case,launch_start,ready_s,scope,version):
    # The open memfd is shared only with one child at a time; KV and expert
    # caches start cold on each arm, with the same immutable fixed tensors.
    start=time.monotonic()
    before_case=budget.count.copy()
    sample,peak=sampler(fd,a.ram_mib*M)
    sample()
    check_swap()
    out.mkdir(exist_ok=False)
    link=out/"ram-only.gguf"
    child=None
    stop=threading.Event()
    watch=None
    faults=[]
    first_visible=[]
    passes={}
    order=[]
    emit("case_start",policy=case,case_start_from_launch_s=start-launch_start,**scope)
    try:
        link.symlink_to(f"/proc/self/fd/{fd}")
        sock,other=socket.socketpair()
        with sock,other,(out/"backend.log").open("w") as logfile,(out/"generation.txt").open("w") as output:
            sock.settimeout(a.timeout)
            env=dict(os.environ,LD_PRELOAD=str(hook),IW_NANO_MODEL_FD=str(fd),IW_NANO_CONTROL_FD=str(other.fileno()))
            cmd=[str(back),"-m",str(link),"-p",a.prompt,"--no-display-prompt","--no-conversation",
                 "--no-warmup","--no-repack","--fit","off","-ngl","0","-c","128","-b",str(max(4,a.prefill_batch)),"-ub",str(a.prefill_batch),
                 "-t",str(a.threads),"-tb",str(a.threads),"-n",str(a.tokens),"--seed","1","--temp","0",
                 "--color","off","--simple-io","--no-context-shift"]
            gen_start=time.monotonic()
            child=subprocess.Popen(cmd,env=env,pass_fds=(fd,other.fileno()),stdout=output,stderr=logfile)
            other.close()

            def observe():
                if not first_visible:
                    # Physical stdout bytes, not an inferred token timestamp.
                    with (out/"generation.txt").open("rb") as stream:
                        if stream.read(4096).strip():
                            first_visible.append(time.monotonic())

            def watcher():
                while not stop.wait(.05):
                    try:
                        if child.poll() is None:
                            sample(child.pid)
                        observe()
                    except FileNotFoundError:
                        if child.poll() is None:
                            faults.append("watcher lost a live process or output file")
                            child.kill()
                        return
                    except Exception as exc:
                        faults.append(str(exc))
                        if child.poll() is None:
                            child.kill()
                        return

            watch=threading.Thread(target=watcher,daemon=True)
            watch.start()
            while (rec:=receive(sock,72)) is not None:
                layer,rows,ids=route_ids(rec,routes,a.prefill_batch)
                before=budget.count.copy()
                route_start=time.monotonic()
                miss=pager.ensure(layer,ids)
                sock.sendall(b"Y")
                elapsed=time.monotonic()-route_start
                passes.setdefault(layer,[]).append(rows)
                event=dict(layer=layer,rows=rows,ids=ids,miss=miss,http_bytes=budget.count[0]-before[0],
                           requests=budget.count[1]-before[1],elapsed_s=elapsed,pass_index=len(passes[layer]))
                order.append(event)
                emit("route",**event,**scope)
            rc=child.wait(timeout=30)
            stop.set()
            watch.join()
            observe()
        text=(out/"generation.txt").read_text()
        log=(out/"backend.log").read_text()
        if faults or rc or set(passes)!=set(routes) or not first_visible or not text.strip() or "IW_NANO_MAP " not in log:
            raise RuntimeError(f"backend did not complete a verified pass: {rc=}, {len(passes)=}, {faults=}; see backend.log")
        p,d,p_s,d_s=backend_counts(log)
        shape=checked_graph_rows(log,passes)
        if a.compare_policies and d<8:
            raise RuntimeError(f"comparison requires >=8 native decode steps, got {d}")
        if a.expect and not re.search(a.expect,text):
            raise RuntimeError(f"unexpected model output {text!r}")
        decode=[ev for ev in order if ev["pass_index"]>len(shape)-d]
        sizes={l:sum(n for _,n,*_ in bank) for l,bank in routes.items()}
        seen=set()
        first_bytes=[0]*d
        for e in order:
            l=e["layer"]
            current={(l,i) for i in e["ids"]}
            if e["pass_index"]>len(shape)-d:
                first_bytes[e["pass_index"]-(len(shape)-d)-1]+=sizes[l]*len(current-seen)
            seen.update(current)
        check_swap()
        end=time.monotonic()
        ttf=first_visible[0]-gen_start
        # In a paired run neither arm repeats staging. Keep wall timestamps
        # and expose an additive staging+case TTFT separately as a derived value.
        summary=dict(text=text,elapsed_s=end-launch_start,generation_s=end-gen_start,
                     http_bytes=budget.count[0],requests=budget.count[1],
                     peak_accounted_ram_bytes=peak[0],peak_memfd_bytes=peak[1],
                     no_persistent_weight_file=True,zero_swap=True,
                     case_http_bytes=budget.count[0]-before_case[0],case_requests=budget.count[1]-before_case[1],
                     case_time_s=end-start,policy=case,
                     expert_payload_bytes=pager.transferred, layers=len(passes),min_route_passes=len(shape),
                     route_rows_by_pass=shape, prefill_batch=a.prefill_batch,cache_mib=a.cache_mib,max_http_mib=a.max_http_mib,
                     first_visible_from_launch_s=first_visible[0]-launch_start,first_visible_from_backend_s=ttf,
                     first_visible_from_case_s=first_visible[0]-start,staging_plus_case_ttft_s=ready_s+(first_visible[0]-start),
                     native_prompt_positions=p,native_prompt_eval_s=p_s,native_decode_steps=d,native_decode_s=d_s,
                     decode_tokens_per_s=d/d_s if d and d_s else None,
                     decode_http_bytes=sum(e["http_bytes"] for e in decode),
                     decode_requests=sum(e["requests"] for e in decode),
                     decode_controller_wait_s=sum(e["elapsed_s"] for e in decode),
                     decode_first_ever_bytes_by_position=first_bytes,
                     cache_hits=pager.hits,cache_misses=pager.misses,backend=version.strip())
        emit("summary",**summary,**scope)
        return summary,order
    finally:
        stop.set()
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        if watch is not None:
            watch.join()
        link.unlink(missing_ok=True)


def run(a):
    start=time.monotonic()
    back=a.backend.resolve(strict=True)
    version=subprocess.check_output([back,"--version"],stderr=subprocess.STDOUT,text=True)
    if BUILD not in version:
        raise ValueError(f"expected pinned llama.cpp ({BUILD})")
    if not a.plan:
        check_swap()
    url,size=source(a.source)
    budget=Budget(a.max_http_mib*M)
    remote=ExactRanges(url,size)
    fd=None
    try:
        get=budget.measured(remote)
        meta,head,tensors,header_wire=index(get,size)
        routes,dense=plan(C.CDLL(str(back.parent/"libggml-base.so")),head,tensors,size)
        fixed=len(head)+sum(hi-lo for lo,hi in dense)
        sizes={l:sum(n for _,n,*_ in bank) for l,bank in routes.items()}
        emit("layout",source=url,size=size,header_bytes=len(head),indexed_http_bytes=header_wire,fixed_bytes=fixed,
             routed_layers=sorted(routes),expert_bytes_by_layer=sizes,uncached_decode_expert_bytes=10*sum(sizes.values()),
             available_bytes=available(),block_count=meta.get("nemochonk.block_count"))
        if a.plan:
            return
        hook=a.hook.resolve(strict=True)
        cap=a.ram_mib*M
        cache=a.cache_mib*M
        checked_batch_cache(routes,a.prefill_batch,cache)
        if fixed+cache+450*M>cap or fixed+cache+MIN_FREE+192*M>available():
            raise MemoryError("insufficient RAM for the fixed tensors + expert cache with safety headroom")
        fd=os.memfd_create("iw-nemochonk-web",os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        os.ftruncate(fd,size)
        fcntl.fcntl(fd,getattr(fcntl,"F_ADD_SEALS",1033),getattr(fcntl,"F_SEAL_GROW",4)|getattr(fcntl,"F_SEAL_SHRINK",2))
        out=a.output.resolve()
        if a.compare_policies:
            out.mkdir(exist_ok=False,parents=True)
        else:
            out.parent.mkdir(exist_ok=True,parents=True)
        if os.pwrite(fd,head,0)!=len(head):
            raise IOError("short header write")
        sample,stage_peak=sampler(fd,cap)
        with ThreadPoolExecutor(a.workers) as pool:
            stager=NanoPager(fd,routes,pool,cache,fetch=get,gap=0)
            transferred=len(head)
            for i in range(0,len(dense),a.workers):
                transferred+=sum(pool.map(stager.write,dense[i:i+a.workers]))
                sample()
                if i%(8*a.workers)==0:
                    emit("staging",fixed_bytes=transferred,total=fixed,http_bytes=budget.count[0])
        if transferred!=fixed:
            raise IOError("incomplete fixed weights")
        allocation=os.fstat(fd).st_blocks*512
        ready_s=time.monotonic()-start
        emit("fixed_ready",fixed_bytes=fixed,http_bytes=budget.count[0],requests=budget.count[1],
             fixed_memfd_allocated_bytes=allocation,elapsed_s=ready_s)
        remote.close()
        remote=None

        policies=("lru","layer-retain") if a.compare_policies else (a.policy,)
        arms=[]
        for policy in policies:
            # New clients and a fresh Pager; no carryover of expert pages or
            # loaded backend state from the previous arm.
            remote=ExactRanges(url,size)
            with ThreadPoolExecutor(a.workers) as pool:
                pager=NanoPager(fd,routes,pool,cache,fetch=budget.measured(remote),gap=0,policy=policy)
                scope={"case":policy} if a.compare_policies else {}
                s,events=complete(a,back,hook,fd,out/policy if a.compare_policies else out,routes,pager,budget,
                                  policy,start,ready_s,scope,version)
                arms.append((s,events))
                if a.compare_policies:
                    pager.release()
                    remaining=os.fstat(fd).st_blocks*512
                    if remaining!=allocation:
                        raise RuntimeError(f"after release expected exact fixed memfd allocation {allocation}, got {remaining}")
                    emit("expert_cache_cleared",case=policy,fixed_memfd_allocated_bytes=remaining,expert_payload_bytes=0)
            remote.close()
            remote=None
        if a.compare_policies:
            (a0,e0),(a1,e1)=arms
            routes_equal=[(e["layer"],e["rows"],e["ids"]) for e in e0]==[(e["layer"],e["rows"],e["ids"]) for e in e1]
            stdout_equal=(out/"lru"/"generation.txt").read_bytes()==(out/"layer-retain"/"generation.txt").read_bytes()
            if not routes_equal or not stdout_equal or a0["native_decode_steps"]!=a1["native_decode_steps"]:
                raise RuntimeError("A/B route sets, stdout or decode count did not match")
            emit("comparison",routes_equal=routes_equal,output_stdout_equal=stdout_equal,
                 http_bytes=budget.count[0],requests=budget.count[1],staging_seconds=ready_s,
                 peak_accounted_ram_bytes=max(stage_peak[0],a0["peak_accounted_ram_bytes"],a1["peak_accounted_ram_bytes"]),
                 minima_headroom_mib=MIN_FREE//M,elapsed_s=time.monotonic()-start)
    finally:
        if fd is not None:
            os.close(fd)
        if remote is not None:
            remote.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--hook",type=Path,default=Path("pager.so"))
    p.add_argument("--source",choices=SOURCES,default="ud-iq2")
    p.add_argument("--plan",action="store_true")
    p.add_argument("--output",type=Path,default=Path(".tmp/nemochonk-web-run"))
    p.add_argument("--prompt",default="1+1=")
    p.add_argument("--expect",help="Optional regular expression required in model output")
    p.add_argument("--tokens",type=int,choices=range(1,25),default=3)
    p.add_argument("--workers",type=int,choices=range(1,13),default=8)
    p.add_argument("--threads",type=int,choices=range(1,17),default=4)
    p.add_argument("--cache-mib",type=int,choices=range(40,513),default=96)
    p.add_argument("--ram-mib",type=int,default=4096)
    p.add_argument("--prefill-batch",type=int,choices=range(1,9),default=1,
                   help="Prompt positions per native graph; decoding stays single-position")
    p.add_argument("--max-http-mib",type=int,default=8192,
                   help="Cap scheduled range-body bytes (excludes redirects, retries and protocol overhead)")
    p.add_argument("--policy",choices=("lru","layer-retain"),default="lru",
                   help="Experimental bounded layer retention, or the unchanged global LRU")
    p.add_argument("--compare-policies",action="store_true",
                   help="Run cold LRU and layer retention with one fixed-weight staging, >=8 decode steps each")
    p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args()
    if a.max_http_mib<=0 or a.timeout<=0 or a.ram_mib<=0 or len(a.prompt)>64 or (not a.plan and not a.prompt):
        p.error("positive budget/timeout and at most 64 prompt characters")
    if a.compare_policies and (a.plan or a.policy!="lru" or a.tokens<9):
        p.error("comparison requires normal inference, default --policy, and --tokens >= 9")
    run(a)
if __name__=="__main__": main()
