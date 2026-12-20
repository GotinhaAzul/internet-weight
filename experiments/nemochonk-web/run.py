"""NemoChonk Nano: exact HTTP ranges, sparse RAM-backed GGUF, one CPU slot."""
import argparse
import ctypes as C
import fcntl
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from weights import ExactRanges, M, SOURCES, index, plan, source
from run_sparse_qwen import Pager, available, emit, proc, receive

MIN_FREE = 850*M
BUILD = "build 13554, commit 765f2807b"

def run(a):
    start = time.monotonic()
    back = a.backend.resolve(strict=True)
    version = subprocess.check_output([back,"--version"],stderr=subprocess.STDOUT,text=True)
    if BUILD not in version:
        raise ValueError(f"expected pinned llama.cpp ({BUILD})")
    if a.plan is False and len(Path("/proc/swaps").read_text().splitlines()) != 1:
        raise ValueError("swap must be disabled")
    url, size = source(a.source)
    remote = ExactRanges(url,size)
    fd = sock = other = child = logfile = None
    link = None
    stop = threading.Event()
    member = []
    peak = [0,0]
    count = [0,0]
    accounting = threading.Lock()
    def get(lo,hi):
        raw = remote(lo,hi)
        with accounting:
            count[0] += len(raw)
            count[1] += 1
        return raw
    try:
        meta, head, tensors, header_wire = index(get,size)
        routes, dense = plan(C.CDLL(str(back.parent/"libggml-base.so")),head,tensors,size)
        fixed = len(head)+sum(b-lo for lo,b in dense)
        uncached = 10*sum(row[1] for bank in routes.values() for row in bank)
        emit("layout", source=url, size=size, header_bytes=len(head), indexed_http_bytes=header_wire,
             fixed_bytes=fixed, routed_layers=sorted(routes), uncached_decode_expert_bytes=uncached,
             available_bytes=available(), block_count=meta.get("nemochonk.block_count"))
        if a.plan:
            return
        hook = a.hook.resolve(strict=True)
        cap = a.ram_mib*M
        cache = a.cache_mib*M
        if fixed+cache+450*M>cap or fixed+cache+MIN_FREE+192*M>available():
            raise MemoryError("insufficient RAM for the fixed tensors + expert cache with safety headroom")
        fd = os.memfd_create("iw-nemochonk-web",os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        os.ftruncate(fd,size)
        fcntl.fcntl(fd,getattr(fcntl,"F_ADD_SEALS",1033),getattr(fcntl,"F_SEAL_GROW",4)|getattr(fcntl,"F_SEAL_SHRINK",2))
        out = a.output.resolve()
        out.mkdir(exist_ok=False,parents=True)
        link = out/"ram-only.gguf"
        link.symlink_to(f"/proc/self/fd/{fd}")
        if os.pwrite(fd,head,0)!=len(head):
            raise IOError("short header write")
        def sample():
            alloc = os.fstat(fd).st_blocks*512
            used = alloc+proc(os.getpid())
            if child is not None and child.poll() is None:
                used += proc(child.pid)
            peak[0]=max(peak[0],used)
            peak[1]=max(peak[1],alloc)
            if used>cap or available()<MIN_FREE:
                raise MemoryError(f"RAM guard: {used} accounted, {available()} host bytes available")
        with ThreadPoolExecutor(a.workers) as pool:
            p = Pager(fd,routes,pool,cache,fetch=get,gap=0)
            transferred = len(head)
            for i in range(0,len(dense),a.workers):
                transferred += sum(pool.map(p.write,dense[i:i+a.workers]))
                sample()
                if i%(8*a.workers)==0:
                    emit("staging",fixed_bytes=transferred,total=fixed,http_bytes=count[0])
            if transferred!=fixed:
                raise IOError("incomplete fixed weights")
            emit("fixed_ready",fixed_bytes=fixed,http_bytes=count[0],elapsed_s=time.monotonic()-start)
            sock,other=socket.socketpair()
            sock.settimeout(a.timeout)
            env=dict(os.environ,LD_PRELOAD=str(hook),IW_NANO_MODEL_FD=str(fd),
                     IW_NANO_CONTROL_FD=str(other.fileno()))
            cmd=[str(back),"-m",str(link),"-p",a.prompt,"--no-display-prompt","--no-conversation",
                 "--no-warmup","--no-repack","--fit","off","-ngl","0","-c","128","-b","4","-ub","1",
                 "-t",str(a.threads),"-tb",str(a.threads),"-n",str(a.tokens),"--seed","1","--temp","0",
                 "--color","off","--simple-io","--no-context-shift"]
            logfile=(out/"backend.log").open("w")
            output=(out/"generation.txt").open("w")
            gen_start=time.monotonic()
            with output:
                child=subprocess.Popen(cmd,env=env,pass_fds=(fd,other.fileno()),stdout=output,stderr=logfile)
                other.close()
                def watcher():
                    while not stop.wait(.05):
                        try:
                            sample()
                        except FileNotFoundError:
                            return
                        except Exception as exc:
                            member.append(str(exc))
                            if child.poll() is None:child.kill()
                            return
                watch=threading.Thread(target=watcher,daemon=True)
                watch.start()
                seen=set()
                passes={}
                while (rec:=receive(sock,72)) is not None:
                    layer,rows=struct.unpack_from("<II",rec)
                    ids=[i for i in range(512) if rec[8+i//8] & (1 << (i%8))]
                    if rows!=1 or len(ids)!=10 or layer not in routes:
                        raise ValueError(f"unexpected route message: {layer=} {rows=} {len(ids)=}")
                    before=count[0]
                    route_start=time.monotonic()
                    miss=p.ensure(layer,ids)
                    sock.sendall(b'Y')
                    seen.add(layer)
                    passes[layer]=passes.get(layer,0)+1
                    emit("route",layer=layer,ids=ids,miss=miss,http_bytes=count[0]-before,
                         elapsed_s=time.monotonic()-route_start,pass_index=passes[layer])
                rc=child.wait(timeout=30)
                stop.set();watch.join()
            text=(out/"generation.txt").read_text()
            log=(out/"backend.log").read_text()
            if member or rc or seen!=set(routes) or any(v<2 for v in passes.values()) or not text.strip() or "IW_NANO_MAP " not in log:
                raise RuntimeError(f"backend did not complete a verified pass: {rc=}, {len(seen)=}, {member=}; see backend.log")
            if a.expect and not re.search(a.expect,text):
                raise RuntimeError(f"unexpected model output {text!r}")
            emit("summary", text=text, elapsed_s=time.monotonic()-start, generation_s=time.monotonic()-gen_start,
                 http_bytes=count[0], requests=count[1], expert_payload_bytes=p.transferred, peak_accounted_ram_bytes=peak[0],
                 peak_memfd_bytes=peak[1], no_persistent_weight_file=True, zero_swap=True, layers=len(seen),
                 min_route_passes=min(passes.values()), cache_hits=p.hits,cache_misses=p.misses,backend=version.strip())
    finally:
        stop.set()
        if child is not None and child.poll() is None: child.kill();child.wait()
        if logfile is not None: logfile.close()
        if other is not None: other.close()
        if sock is not None: sock.close()
        if link is not None: link.unlink(missing_ok=True)
        if fd is not None: os.close(fd)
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
    p.add_argument("--tokens",type=int,choices=range(1,9),default=3)
    p.add_argument("--workers",type=int,choices=range(1,13),default=8)
    p.add_argument("--threads",type=int,choices=range(1,17),default=4)
    p.add_argument("--cache-mib",type=int,choices=range(40,513),default=96)
    p.add_argument("--ram-mib",type=int,default=4096)
    p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args()
    if a.timeout<=0 or a.ram_mib<=0 or len(a.prompt)>64 or (not a.plan and not a.prompt):
        p.error("positive budget/timeout and at most 64 prompt characters")
    run(a)
if __name__=="__main__": main()
