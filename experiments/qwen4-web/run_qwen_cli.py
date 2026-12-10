"""Use the pinned GGUF pager without an HTTP inference connection."""
import argparse,contextlib,ctypes as C,fcntl,json,os,socket,struct,subprocess,threading,time,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hf_ranges import ExactRanges
from layout import M,NAME,PLE,SIZE,layout
from run_sparse_qwen import CAP,Pager,available,emit,proc,receive

def run(a, audit=None):
    job_start=time.monotonic()
    def event(event,**kw):
        print(json.dumps(dict(event=event,**kw),ensure_ascii=False),file=audit or sys.stdout,flush=True)
    if len(Path('/proc/swaps').read_text().splitlines())!=1: raise RuntimeError('swap active')
    backend=a.backend.resolve()
    transport=ExactRanges()
    fd=None;sock=child=None;server=None;stop=threading.Event()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    model=out/NAME
    peak=[0]
    terminal=getattr(a,'tui_feed',False)
    def feed(event,**kv):
        if terminal:
            record=(json.dumps(dict(iw_event=event,**kv),ensure_ascii=True)+'\n').encode()
            os.write(2,record)
    feed('phase',phase='metadata',detail='GGUF remoto fixado · ISTA IQ2_S')
    try:
        meta,header,experts,dense=layout(C.CDLL(str(backend.parent/'libggml-base.so')),transport)
        fixed=len(header)+sum(b-a for a,b in dense)
        if fixed+a.cache_mb*10**6+950*M>CAP or available()<fixed+a.cache_mb*10**6+1200*M:
            raise MemoryError('insufficient host headroom')
        fd=os.memfd_create('qwen4-web-cli',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        os.ftruncate(fd,SIZE)
        fcntl.fcntl(fd,getattr(fcntl,'F_ADD_SEALS',1033),6)
        model.symlink_to(f'/proc/self/fd/{fd}')
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            pager=Pager(fd,experts,pool,a.cache_mb*10**6,fetch=transport,gap=getattr(a,"range_gap_kib",0)*1024)
            sent=os.pwrite(fd,header,0)
            feed('download',web_received_bytes=sent,download_total_bytes=fixed)
            start=time.monotonic()
            for i in range(0,len(dense),a.workers):
                sent+=sum(pool.map(pager.write,dense[i:i+a.workers]))
                if available()<900*M:raise MemoryError('host headroom during startup')
                feed('download',web_received_bytes=sent,download_total_bytes=fixed)
                if (i//a.workers)%4==0:event('dense_progress',bytes=sent,total=fixed,seconds=time.monotonic()-start)
            if sent!=fixed:raise RuntimeError('short dense stage')
            feed('download_ready',web_received_bytes=fixed,download_total_bytes=fixed)
            event('dense_ready',source_bytes=fixed,seconds=time.monotonic()-start,pinned_layers=[39],metadata=meta)
            for turn,prompt in enumerate([a.prompt,*a.again],1):
                before=(pager.transferred,pager.hits,pager.misses,pager.requests,pager.wire_bytes)
                if turn != 1:
                    stop.clear()
                errors=[];pieces=[];seen=set();step=-1
                stats=None;last=None;unique_hits=0
                turn_out=out if turn==1 else out/f"turn-{turn:02d}"
                if turn!=1:
                    turn_out.mkdir()
                sock,child=socket.socketpair()
                env=dict(os.environ,IW_QWEN_PIN_LAST="1",IW_SPARSE_MODEL_FD=str(fd),IW_SPARSE_CONTROL_FD=str(child.fileno()),
                         LD_PRELOAD=str(a.hook.resolve()),LD_LIBRARY_PATH=str(backend.parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
                cmd=[str(backend),'-m',str(model),'--ple',PLE,'--fit','off','--no-warmup','--no-repack','-ngl','0',
                     '-c','256','-t','4','-tb','4','-b','8','-ub','8','-no-cnv','--no-display-prompt','--temp','0','-n',str(a.tokens),'-p',prompt]
                event('launch',turn=turn,prompt=prompt,tokens=a.tokens,cache_start_bytes=pager.used)
                model_t=time.monotonic()
                feed('load')
                with (turn_out/'server.log').open('wb',buffering=0) as errlog,(turn_out/'stdout.log').open('wb',buffering=0) as outlog:
                    server=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE if terminal else errlog,bufsize=0,
                                            env=env,pass_fds=(fd,child.fileno()))
                    child.close()
                    def watch():
                        while not stop.wait(.05) and server.poll() is None:
                            try:
                                value=os.fstat(fd).st_blocks*512+proc(server.pid)+proc(os.getpid())
                                peak[0]=max(peak[0],value)
                                if value>CAP or available()<850*M:raise MemoryError('sampled memory guard')
                            except FileNotFoundError:return
                            except BaseException as exc:errors.append(repr(exc));server.kill();return
                    def native():
                        for row in server.stderr:
                            errlog.write(row)
                            try:
                                stats=json.loads(row)
                            except ValueError:
                                continue
                            message=stats.pop('iw_event',None) if isinstance(stats,dict) else None
                            if not message:
                                continue
                            if message=='token':
                                stats['ttft_s']+=model_t-job_start
                            for k in ('checkpoint_bytes','web_received_bytes','range_requests','ram_hits'):
                                stats.pop(k,None)  # the main panel reports only exact GGUF counts
                            feed(message,**stats)
                    err_reader=None
                    if terminal:
                        err_reader=threading.Thread(target=native,daemon=True)
                        err_reader.start()
                    def stdout():
                        while (data:=server.stdout.read(128)):
                            outlog.write(data);pieces.append(data)
                            if terminal:
                                sys.stdout.buffer.write(data)
                                sys.stdout.buffer.flush()
                            event('stdout',text=data.decode('utf-8','replace'),seconds=time.monotonic()-model_t,turn=turn,expert_bytes=pager.transferred-before[0])
                    w=threading.Thread(target=watch,daemon=True);w.start()
                    reader=threading.Thread(target=stdout,daemon=True);reader.start()
                    sock.settimeout(2400)
                    while (rec:=receive(sock,40)) is not None:
                        l,n=struct.unpack_from('<II',rec)
                        ids={i for i in range(256) if rec[8+i//8]&(1<<(i%8))}
                        key=(l,n,rec[8:])
                        if key == last:
                            # Qwen emits matching argsort / top-k callbacks consecutively.
                            # Nothing was evicted between them; count the routed set once.
                            sock.sendall(b'Y')
                            continue
                        last=key
                        if l == 0:
                            if stats is not None: event('expert_step',**stats)
                            step+=1
                            stats=dict(turn=turn,step=step,input_tokens=n,hits=0,misses=0,bytes=0,range_requests=0,paging_s=0.,layers=0)
                        if stats is None or l != stats['layers']:
                            raise RuntimeError('unexpected router layer order')
                        net,queries=pager.transferred,pager.requests
                        t=time.monotonic()
                        miss=pager.ensure(l,ids);seen.add(l)
                        if miss or l==0:
                            feed('experts',web_received_bytes=fixed+pager.wire_bytes,
                                 expert_bytes=pager.transferred,range_requests=pager.requests,
                                 ram_hits=pager.hits,peak_rss_bytes=peak[0],
                                 detail=f'camada {l+1}/39 · experts via HTTP')
                        stats['paging_s']+=time.monotonic()-t
                        stats['hits']+=len(ids)-miss
                        unique_hits+=len(ids)-miss;stats['misses']+=miss
                        stats['bytes']+=pager.transferred-net;stats['range_requests']+=pager.requests-queries
                        stats['layers']+=1
                        sock.sendall(b'Y')
                    if stats is not None: event('expert_step',**stats)
                    code=server.wait(timeout=10);reader.join();stop.set();w.join();server.stdout.close()
                    if err_reader:
                        err_reader.join()
                        server.stderr.close()
                    feed('experts',web_received_bytes=fixed+pager.wire_bytes,
                         expert_bytes=pager.transferred,range_requests=pager.requests,ram_hits=pager.hits,
                         peak_rss_bytes=peak[0])
                generated=b''.join(pieces).decode('utf-8','replace').strip()
                event('summary',turn=turn,exit_code=code,errors=errors,stdout=generated,all_paged_layers_observed=set(range(39)).issubset(seen),
                     core_source_bytes=fixed+pager.transferred,turn_expert_bytes=pager.transferred-before[0],
                     turn_expert_hits=unique_hits,turn_expert_misses=pager.misses-before[2],
                     turn_range_requests=pager.requests-before[3],turn_expert_wire_bytes=pager.wire_bytes-before[4],cache_end_bytes=pager.used,
                     peak_bytes=peak[0],swap_bytes=0,turn_s=time.monotonic()-model_t,end_to_end_s=time.monotonic()-start)
                if code or errors or not generated or not set(range(39)).issubset(seen) or stats['layers']!=39:raise RuntimeError('incomplete proof')
                sock.close();sock=None;child=None;server=None
    finally:
        stop.set()
        if server is not None and server.poll() is None:server.kill();server.wait()
        if sock:sock.close()
        if child:child.close()
        if fd is not None:os.close(fd)
        model.unlink(missing_ok=True)
        transport.close()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',type=Path,required=True);p.add_argument('--hook',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cache-mb',type=int,default=1450)
    p.add_argument('--workers',type=int,default=20);p.add_argument('--tokens',type=int,default=3)
    p.add_argument('--again',action='append',default=[],metavar='PROMPT',help='run another prompt with the same RAM-resident GGUF and experts')
    p.add_argument('--prompt',default='1+1=')
    p.add_argument('--range-gap-kib',type=int,choices=(0,384,512,768),default=0)
    p.add_argument('--tui-feed',action='store_true')
    a=p.parse_args()
    if a.tui_feed:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.with_suffix('.events.jsonl').open('x') as audit:
            run(a,audit)
    else:
        run(a)
if __name__=='__main__':main()
