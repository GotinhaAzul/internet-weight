#!/usr/bin/env python3
"""Experimental exact CPU Gemma 26B Q4: run with an incomplete local checkpoint."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from install_gemma26 import CPU, GIB, MODEL, runtime
from gemma_hybrid_layout import Layout, Origin, RangeStore
from pager import PAGE, Pager, punch, split, stage_fixed

MIB=1024**2
META_SHA256="43b57340d78fe693369d0f502b5d1462d5035f6db0c6dac67a00d5cbaadbb88a"

def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)),file=sys.stderr,flush=True)

def local_weight_plan(layout, fixed):
    """Select whole expert pairs evenly across layers under a 75% byte cap."""
    budget = layout.size * 3 // 4 - fixed
    remaining = budget
    keys = []
    layers = sorted(layer for layer, kind in layout.experts if kind == 'gate_up')
    for i in range(layout.expert_count):
        for layer in layers:
            expert = (i + layer * 17) % layout.expert_count
            spans = [layout.experts[layer, k].expert_span(expert) for k in ('gate_up', 'down')]
            pair = sum(n for _, n in spans)
            if pair <= remaining:
                remaining -= pair
                keys.extend(key for off, n in spans for key in split(off, n))
    return tuple(sorted(keys)), budget - remaining


class SplitStore:
    def __init__(self, local, remote, resident):
        self.local, self.remote = local, remote
        self.resident = frozenset(resident)

    def read(self, off, n):
        return (self.local if (off, n) in self.resident else self.remote).read(off, n)


def prime_weights(store, keys, pool):
    batch = 32
    for i in range(0, len(keys), batch):
        futures = [pool.submit(store.read, *key) for key in keys[i:i+batch]]
        for f in futures:
            f.result()
        if i % 128 == 0 or i + batch >= len(keys):
            emit('preload', completed_ranges=min(i+batch, len(keys)), total_ranges=len(keys))


def find_backend(args):
    if not args.backend:
        return runtime((CPU,),args.dir)
    exe=args.backend.resolve(strict=True)
    env={k:v for k,v in os.environ.items()
         if not k.startswith(("LLAMA_ARG_", "IW_")) and k not in ("LD_PRELOAD","LD_LIBRARY_PATH")}
    env['LD_LIBRARY_PATH']=str(exe.parent)
    version=subprocess.run([str(exe),'--version'],env=env,text=True,capture_output=True,timeout=10,check=True)
    if '90cbf22e9' not in version.stdout+version.stderr:
        raise ValueError('the mmap/graph hook requires llama.cpp b13046 (90cbf22e9)')
    return exe,env

def launch(args, path, fd, layout, store, const_bytes, context, trace=None):
    exe, env = find_backend(args)
    hook=path / 'gemma-pager.so'
    headers=ROOT/'experiments/qwen3.8-flash-next/headers'
    cc=shutil.which('cc')
    if not cc:
        raise ValueError('a C compiler (cc) is required to build the pinned Linux hook')
    subprocess.run([cc,'-O2','-Wall','-Wextra','-Werror','-shared','-fPIC','-I',str(headers),
                    str(Path(__file__).with_name('gemma_pager.c')),'-ldl','-o',str(hook)],check=True)
    parent,child=socket.socketpair()
    with parent,child:
        parent.settimeout(args.timeout)
        env.update(LD_PRELOAD=str(hook),IW_GEMMA_MODEL_FD=str(fd),IW_GEMMA_CONTROL_FD=str(child.fileno()))
        cmd=[str(exe),'-m',f'/proc/self/fd/{fd}','-p',args.prompt,
             '-n',str(args.tokens),'-c',str(context),'-t',str(args.threads),
             '-b',str(args.batch),'-ub',str(args.batch),'-ngl','0','--fit','off',
             '--load-mode','mmap','--lazy-mode','off','--moe-cache-mib','0',
             '--no-repack','--no-warmup','--simple-io','--no-display-prompt','-no-cnv',
             '--temp','0','--seed','42']
        pager=Pager(fd,layout.experts,store.read,args.mode,args.batch,trace=trace)
        start=time.monotonic()
        output=dict(first=None, visible=bytearray(), failed=False)
        def relay(source):
            try:
                for chunk in iter(lambda:source.read1(4096),b''):
                    if output['first'] is None and chunk.strip():
                        output['first']=round(time.monotonic()-start,3)
                        if trace is not None:
                            trace('first_text',seconds=output['first'])
                    output['visible'].extend(chunk)
            except OSError:
                output['failed']=True
        with (path/'backend.log').open('w+b') as log:
            with subprocess.Popen(cmd,env=env,pass_fds=(fd,child.fileno()),stdout=subprocess.PIPE,stderr=log) as proc:
                child.close()
                reader=threading.Thread(target=relay,args=(proc.stdout,),daemon=True)
                reader.start()
                try:
                    pager.serve(parent)
                    code=proc.wait(timeout=15)
                except BaseException as exc:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    log.seek(0)
                    tail=log.read().decode(errors='replace').splitlines()[-12:]
                    raise RuntimeError(f'inference aborted: {exc}\n' + '\n'.join(tail)) from exc
                finally:
                    reader.join(timeout=3)
            log.seek(0)
            lines=log.read().decode(errors='replace').splitlines()
            routes=pager.stats['route_events']
            if (code or not routes or routes%30 or pager.stats['expert_ops']!=routes*2
                or 'IW_GEMMA_HOOK protocol=1' not in lines):
                raise RuntimeError(f'backend exit {code}, missing valid expert operations; '
                                   + '\n'.join(lines[-18:]))
            content=bytes(output['visible']).strip()
            if output['failed'] or reader.is_alive() or not content or content.lower() == b'[end of text]':
                raise RuntimeError('backend produced no usable visible text')
        sys.stdout.buffer.write(output['visible'])
        sys.stdout.buffer.flush()
        emit('result', seconds=round(time.monotonic()-start,3), first_text_from_backend_s=output['first'],
             fixed_staged_bytes=const_bytes, mode=args.mode, complete_file_present=False, **pager.stats)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=ROOT/'models/gemma26-hybrid',
                   help='Local sparse-file-capable SSD directory, also holds persistent cache')
    p.add_argument('--ram-staging',action='store_true',help='Use a sparse memfd instead of SSD for the working file; Linux test option')
    p.add_argument('--metadata',type=Path,help='Reuse a local 16 MiB prefix only after checking the pinned metadata SHA-256')
    p.add_argument('--backend',type=Path,help='Existing CPU llama-completion b13046; otherwise install it')
    p.add_argument('--mode',choices=('sync','overlap'),default='overlap')
    p.add_argument('--cache-gib',type=float,default=7.0,help='Persistent cache maximum (working sparse file is separate)')
    p.add_argument('--local-75',action='store_true',help='Prefetch about 75%% of checkpoint bytes; the rest are never persisted')
    p.add_argument('--preload-only',action='store_true',help='Fill the 75%% cache without running inference')
    p.add_argument('--ram-mib',type=int,default=64,help='RAM cache maximum, not a process RAM limit')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--batch',type=int,choices=(1,2,4,8),default=1,help='More prompt tokens per batch can increase expert traffic')
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--tokens',type=int,default=8)
    p.add_argument('--timeout',type=int,default=180,help='Idle time before aborting a native run')
    p.add_argument('--prompt',default='1+1=')
    p.add_argument('--plan',action='store_true',help='Read only pinned GGUF metadata; show the disk budget and exit')
    p.add_argument('--trace-jsonl',type=Path,help='Save routing, exact cache reads and waits; fail if the local-75 cache is incomplete')
    args=p.parse_args(argv)
    if args.trace_jsonl and (not args.local_75 or args.plan or args.preload_only):
        p.error('--trace-jsonl requires an inference run with --local-75')
    if args.trace_jsonl and args.trace_jsonl.exists():
        p.error('--trace-jsonl must name a new file')
    if platform.system()!='Linux' or platform.machine()!='x86_64' or sys.version_info<(3,12):
        p.error('requires Linux x86-64 and Python 3.12+')
    if not (0<=args.cache_gib<=30 and 0<=args.ram_mib<=1024 and
            1<=args.threads<=64 and 128<=args.context<=2048 and
            1<=args.tokens<=128 and 1<=args.timeout<=900 and 0<len(args.prompt)<=8000):
        p.error('invalid resource limit or prompt')
    if args.preload_only and not args.local_75:
        p.error('--preload-only requires --local-75')
    origin=Origin(MODEL)
    if args.metadata:
        with args.metadata.open('rb') as f:
            prefix=f.read(16*MIB)
    else:
        prefix=origin.read(0,16*MIB)
    layout=Layout.from_reader(lambda off,n:prefix[off:off+n],MODEL.size,require_gemma=True)
    prefix=prefix[:layout.data_offset]
    if hashlib.sha256(prefix).hexdigest()!=META_SHA256:
        raise ValueError('GGUF metadata does not match the official pinned header')
    startup=list(layout.startup_spans())
    fixed=sum(n for _,n in startup)
    if len(layout.experts) != 60 or not all((i,k) in layout.experts for i in range(30) for k in ('gate_up','down')):
        raise ValueError('pinned Gemma 26B must have exactly 30 pairs of fused expert matrices')
    # Pinned Gemma route: eight experts per token. The complete current layer
    # may be queued, including gate/up and down, but never future-layer weights.
    expert_slot=max(sum(layout.experts[i,k].expert_span(0)[1] for k in ('gate_up','down'))
                    for i in range(30))
    live=args.batch*8*expert_slot
    # At most two border pages remain per retired expert range.
    slop=30*2*128*2*PAGE
    selected, expert_bytes = local_weight_plan(layout, fixed) if args.local_75 else ((), 0)
    cap=fixed+expert_bytes if args.local_75 else int(args.cache_gib*GIB)
    required=fixed+live+slop+cap+128*MIB
    staging=args.ram_staging
    disk_required=cap+128*MIB if staging else required
    emit('plan', staging='RAM memfd' if staging else 'local sparse file',weights_bytes=MODEL.size,fixed_bytes=fixed,active_layer_max_bytes=live,
         sparse_padding_max_bytes=slop,cache_cap_bytes=cap,free_disk_recommended_bytes=disk_required,batch=args.batch,
         ram_cache_bytes=args.ram_mib*MIB,device='cpu',
         preloaded_unique_bytes=(fixed+expert_bytes if args.local_75 else None),
         web_only_bytes=(MODEL.size-fixed-expert_bytes if args.local_75 else None))
    if args.plan:
        return 0
    args.dir=args.dir.expanduser().resolve()
    args.dir.mkdir(exist_ok=True,parents=True)
    with (args.dir/'.hybrid.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if staging:
            available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                           if line.startswith('MemAvailable:'))
            if available<fixed+live+slop+args.ram_mib*MIB+1024*MIB:
                raise OSError('not enough free RAM for RAM staging plus a 1 GiB runtime reserve')
        base=(args.dir/('ranges-75' if args.local_75 else 'ranges')) if cap else None
        with RangeStore(origin,base,disk_budget=cap,ram_budget=(args.ram_mib*MIB//2 if args.local_75 else args.ram_mib*MIB),max_chunk=16*MIB) as store, RangeStore(origin,ram_budget=args.ram_mib*MIB//2,max_chunk=16*MIB) as remote, tempfile.TemporaryDirectory(prefix='.iw-hybrid-',dir=args.dir) as tmp:
            if args.trace_jsonl:
                store.cache_only=True
                missing=sum(key not in store.disk for key in selected)
                if missing:
                    raise ValueError(f"{missing} local ranges absent; refusing to predownload. Check --dir.")
            # An interrupted run can reuse existing cache entries. Corrupt
            # entries are freed before replacement, so their space is reusable.
            still_needed=max(0,disk_required-store.stats['disk_bytes']) if args.local_75 else disk_required
            if shutil.disk_usage(args.dir).free<still_needed:
                raise OSError(f'not enough free staging/cache space; need {still_needed/GIB:.2f} GiB free (conservative)')
            path=Path(tmp)
            def staging_file():
                if staging:
                    return os.fdopen(os.memfd_create("iw-gemma-hybrid",os.MFD_CLOEXEC),"w+b")
                return tempfile.TemporaryFile(dir=tmp)
            with staging_file() as probe:
                pwrite_data=bytes(2*PAGE)
                if os.write(probe.fileno(),pwrite_data)!=len(pwrite_data):
                    raise IOError('could not verify filesystem hole punch')
                punch(probe.fileno(),0,2*PAGE)
                if os.fstat(probe.fileno()).st_blocks:
                    raise OSError('the selected filesystem did not release the sparse staging pages')
            with staging_file() as sparse:
                fd=sparse.fileno()
                os.ftruncate(fd,MODEL.size)
                start=time.monotonic()
                def read_fixed(off,n):
                    if off>=len(prefix):
                        return store.read(off,n)
                    first=prefix[off:off+n]
                    return first+store.read(len(prefix),n-len(first)) if len(first)<n else first
                with ThreadPoolExecutor(max_workers=6) as pool:
                    stage_fixed(fd,startup,read_fixed,pool)
                if hashlib.sha256(os.pread(fd,layout.data_offset,0)).hexdigest()!=META_SHA256:
                    raise ValueError('staged GGUF metadata does not match the official pinned header')
                emit('fixed_ready',seconds=round(time.monotonic()-start,3),actual_disk_bytes=os.fstat(fd).st_blocks*512)
                pager_store = store
                if args.local_75:
                    # local deviation: 4 -> 32 workers, batch 8 -> 32; link saturates ~9.3 MiB/s
                    with ThreadPoolExecutor(max_workers=32) as pool:
                        prime_weights(store, selected, pool)
                    emit('local_ready', unique_bytes=fixed+expert_bytes, web_only_bytes=MODEL.size-fixed-expert_bytes,
                         persistent_bytes=store.stats['disk_bytes'])
                    if args.preload_only:
                        return 0
                    pager_store = SplitStore(store, remote, selected)
                before=origin.bytes
                if args.trace_jsonl:
                    with args.trace_jsonl.open('x',encoding='utf-8',buffering=1) as trace_file:
                        trace_lock=threading.Lock()
                        trace_start=time.monotonic_ns()
                        def trace(event, **fields):
                            with trace_lock:
                                trace_file.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns()-trace_start,**fields),
                                                            separators=(',',':'))+'\n')
                        trace('start',batch=args.batch,local_ram_bytes=store.ram_budget,web_ram_bytes=remote.ram_budget)
                        store.trace=lambda event, **fields: trace(event,tier='local',**fields)
                        remote.trace=lambda event, **fields: trace(event,tier='web',**fields)
                        try:
                            launch(args,path,fd,layout,pager_store,fixed,args.context,trace=trace)
                        finally:
                            store.trace=remote.trace=None
                        trace('done',origin_reads=remote.stats['origin_reads'],origin_bytes=remote.stats['origin_bytes'])
                else:
                    launch(args,path,fd,layout,pager_store,fixed,args.context)
                emit('io',origin_requests=origin.requests,origin_body_bytes=origin.bytes,cache=dict(store.stats),
                     generation_origin_bytes=origin.bytes-before, web_only_cache=dict(remote.stats) if args.local_75 else None)
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f'gemma26-q4-hybrid: {exc}')
