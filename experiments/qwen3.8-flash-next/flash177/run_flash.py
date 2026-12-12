"""Single-slot Qwen3.8 Flash-Next IQ3_S over exact remote ranges."""
import argparse, concurrent.futures, ctypes as C, fcntl, json, os, socket, struct, subprocess, threading, time
from pathlib import Path
from hf_ranges import ExactRanges
from layout import parse, M
from ple_rows import PLEClient, install_rows, pinned_table
from run_sparse_qwen import Pager, available, emit, proc, receive

def memfd(name, size):
    fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    os.ftruncate(fd, size)
    fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), 6)
    return fd

def run(args):
    t0 = time.monotonic()
    cap = 6_000_000_000
    if len(Path("/proc/swaps").read_text().splitlines()) != 1: raise RuntimeError("active swap")
    out = args.output.resolve()
    try: out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if Path("flash-early-active").exists() and not args.overlap_stage:
            emit("skip",reason="the staged run already owns this output directory");return
        raise
    back = args.backend.resolve()
    g=C.CDLL(str(back.parent/'libggml-base.so'));g.ggml_row_size.argtypes=[C.c_int,C.c_int64];g.ggml_row_size.restype=C.c_size_t
    revision = json.loads(Path("hf-177.json").read_text())
    files = [x for x in revision["siblings"] if x["rfilename"].startswith("IQ3_S/") and x["rfilename"].endswith(".gguf")]
    assert len(files)==2
    srcs = [ExactRanges("https://huggingface.co/"+revision["id"]+"/resolve/"+revision["sha"]+"/"+x["rfilename"], x["size"]) for x in files]
    routes=[]; ple_client=None; dyl=None; fds=[]; sockets=[]; paths=[]; errors=[]; peak=[0]; stop=threading.Event()
    emb_seen=set(); ple_requested=[0]; ple_s=[0.0]
    stopped=[]
    def sample_memory():
      while not stop.wait(.025):
        try:
          values=sum(os.fstat(f).st_blocks*512 for f in fds)+proc(os.getpid())
          if dyl is not None and dyl.poll() is None:
            values+=proc(dyl.pid)
          peak[0]=max(peak[0],values)
          if values>cap or available()<850*M:
            raise MemoryError(f"RAM guard: {values} bytes sampled (limit {cap})")
        except (FileNotFoundError,ProcessLookupError):
          continue
        except BaseException as e:
          stopped.append(repr(e))
          if dyl is not None and dyl.poll() is None:dyl.kill()
          return
    sampler=threading.Thread(target=sample_memory,daemon=True);sampler.start()
    try:
      with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, concurrent.futures.ThreadPoolExecutor(12) as plepool:
        heads=list(pool.map(lambda q:q(0,16*M),srcs))
        (meta,h1,t1),(pmeta,h2,t2)=[parse(x) for x in heads]
        assert (meta["general.architecture"], meta["qwen4exp.block_count"],meta["qwen4exp.expert_count"],meta["qwen4exp.expert_used_count"]) == ("qwen4exp",48,512,10)
        assert meta["split.no"]==0 and pmeta["split.no"]==1 and meta["split.count"]==pmeta["split.count"]==2
        assert len(t2)==1 and t2[0][0]=="per_layer_token_embd.weight" and t2[0][1]==(160,320001536)
        ple_stride=g.ggml_row_size(t2[0][2],t2[0][1][0]); ple_start=h2+t2[0][3]
        assert ple_start+ple_stride*t2[0][1][1]==files[1]["size"]
        ple_table=pinned_table()
        if args.ple_row_url:
          assert (ple_table.start,ple_table.stride,ple_table.size)==(ple_start,ple_stride,files[1]["size"])
          ple_client=PLEClient(args.ple_row_url,ple_table,os.environ.get("IW_PLE_TOKEN"))
        table={i:[] for i in range(48)}; intervals=[]
        for n,shape,q,offset in t1:
          if n.endswith("_exps.weight"):
            a=h1+offset; stride=g.ggml_row_size(q,shape[0])*shape[1]
            assert len(shape)==3 and shape[2]==512
            table[int(n.split(".")[1])].append((a,stride,n,q));intervals.append((a,a+stride*512))
        assert all(len(x)==3 for x in table.values())
        fixed=[]; p=h1
        for a,b in sorted(intervals)+[(files[0]["size"],)*2]:
          assert p<=a<=b<=files[0]["size"]
          fixed.extend((j,min(j+args.chunk_mib*M,a)) for j in range(p,a,args.chunk_mib*M));p=b
        total=h1+sum(b-a for a,b in fixed)
        emit("layout",metadata=meta,checkpoint_bytes=sum(x["size"] for x in files),fixed_bytes=total,ple_table_bytes=files[1]["size"]-h2,ple_row_bytes=ple_stride,revision=revision["sha"])
        if total+args.cache_mb*10**6+1000*M>cap or (not args.overlap_stage and available()<total+args.cache_mb*10**6+1200*M):raise MemoryError("insufficient RAM before staging")
        def older_finished():
          e=Path("run-hybrid.events.jsonl").read_text()
          return '"event": "cache_stats", "turn": 3' in e or Path("run-hybrid.error.log").stat().st_size>0
        def wait_room(next_bytes):
          until=time.monotonic()+1200
          while not older_finished() and available()<3400*M+next_bytes*2:
            if time.monotonic()>=until:raise MemoryError("timed out waiting for the other run to release RAM")
            time.sleep(2)
        for n,f,head,hn in zip(("flash177-core","flash177-ple"),files,heads,(h1,h2)):
          fd=memfd(n,f["size"]);fds.append(fd);assert os.pwrite(fd,head[:hn],0)==hn
          path=out/Path(f["rfilename"]).name;paths.append(path);path.symlink_to(f"/proc/self/fd/{fd}")
        fd,plefd=fds
        pager=Pager(fd,table,pool,args.cache_mb*10**6,fetch=srcs[0],gap=args.gap_kib*1024)
        staged=h1
        for i in range(0,len(fixed),args.workers):
          batch=fixed[i:i+args.workers]
          if args.overlap_stage: wait_room(sum(b-a for a,b in batch))
          staged+=sum(pool.map(pager.write,batch))
          if available()<950*M:raise MemoryError("insufficient RAM while staging")
          if stopped:raise MemoryError(stopped[-1])
          emit("fixed_progress",bytes=staged,total=total,peak_estimated_bytes=peak[0],seconds=time.monotonic()-t0)
        assert staged==total
        emit("fixed_ready",bytes=staged,seconds=time.monotonic()-t0)
        if args.overlap_stage:
          until=time.monotonic()+1200
          while not older_finished() or available()<args.cache_mb*10**6+1300*M:
            if time.monotonic()>=until:raise MemoryError("insufficient RAM to launch the second model")
            time.sleep(2)
        core,cores=socket.socketpair(); emb,embs=socket.socketpair(); sockets.extend((core,cores,emb,embs))
        for s in (core,emb): s.settimeout(1200)
        env=dict(os.environ,IW_SPARSE_MODEL_FD=str(fd),IW_PLE_MODEL_FD=str(plefd),IW_SPARSE_CONTROL_FD=str(cores.fileno()),IW_PLE_CONTROL_FD=str(embs.fileno()),LD_PRELOAD=str(args.hook.resolve()),LD_LIBRARY_PATH=str(back.parent)+':'+os.environ.get("LD_LIBRARY_PATH",""))
        env.pop("IW_PLE_TOKEN",None)
        cmd=[str(back),"-m",str(paths[0]),"--lazy-mode","on","--fit","off","--no-warmup","--no-repack","-ngl","0","-c","256","-t","4","-tb","4","-b","8","-ub","8","-no-cnv","--no-display-prompt","--temp","0","-n",str(args.tokens),"-p",args.prompt]
        def emb_supply(i):
          a=ple_start+i*ple_stride;b=a+ple_stride
          data=srcs[1](a,b)
          if os.pwrite(plefd,data,a)!=b-a: raise IOError("short PLE write")
          return i
        def ple_thread():
          try:
            while (p:=receive(emb,4)) is not None:
              n,=struct.unpack("<I",p)
              if not 1<=n<=4096:raise ValueError("bad PLE count")
              ids=set(struct.unpack(f"<{n}I",receive(emb,n*4)))
              if max(ids)>=t2[0][1][1]:raise ValueError("bad PLE index")
              started=time.monotonic(); new=ids-emb_seen
              if ple_client:
                supplied=install_rows(plefd,ple_table,emb_seen,new,ple_client)
              else:
                emb_seen.update(plepool.map(emb_supply,new));supplied=len(new)
              ple_requested[0]+=n; latency=time.monotonic()-started; ple_s[0]+=latency
              emit("ple_rows",batch_rows=n,new_rows=supplied,bytes=supplied*ple_stride,supply_s=latency,seconds=time.monotonic()-t0)
              emb.sendall(b"Y")
          except BaseException as e:
            errors.append(repr(e))
            if dyl.poll() is None: dyl.kill()
        with (out/"server.log").open("wb",buffering=0) as log, (out/"stdout.log").open("wb",buffering=0) as stream:
          emit("launch",prompt=args.prompt,tokens=args.tokens,seconds=time.monotonic()-t0)
          dyl=subprocess.Popen(cmd,pass_fds=(*fds,cores.fileno(),embs.fileno()),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=log,env=env,bufsize=0)
          cores.close();embs.close()
          def output():
            while (chunk:=dyl.stdout.read(128)):
              stream.write(chunk);emit("stdout",text=chunk.decode(errors="replace"),seconds=time.monotonic()-t0)
          threads=[threading.Thread(target=x,daemon=True) for x in (ple_thread,output)]
          for th in threads:th.start()
          last=None; seen=set(); want=0
          while (rec:=receive(core,72)) is not None:
            layer, n=struct.unpack("<II",rec[:8]); mask=rec[8:]; key=(layer,n,mask)
            if key!=last:
              if layer==0:want=0
              if layer!=want:raise RuntimeError(f"route order: {layer}!={want}")
              ids={i for i in range(512) if mask[i//8]&(1<<(i%8))}
              miss=pager.ensure(layer,ids);seen.add(layer);want+=1; last=key
              if layer in (0,11,23,35,46,47):emit("routed",layer=layer,input_tokens=n,missing=miss,wire_bytes=pager.wire_bytes,seconds=time.monotonic()-t0)
            core.sendall(b"Y")
          code=dyl.wait(timeout=15); stop.set()
          for th in threads:th.join(timeout=5)
        text=(out/"stdout.log").read_text(errors="replace").strip()
        emit("summary",stdout=text,exit_code=code,errors=errors+stopped,observed_layers=sorted(seen),fixed_bytes=staged,
             core_http_bytes=16*M+staged-h1+pager.wire_bytes,ple_http_bytes=16*M+(ple_client.stats["response_body_bytes"] if ple_client else len(emb_seen)*ple_stride),
             ple_rows=len(emb_seen),ple_requested=ple_requested[0],ple_supply_seconds=ple_s[0],ple_batch_http=ple_client.stats if ple_client else None,peak_estimated_bytes=peak[0],swap_bytes=0,seconds=time.monotonic()-t0)
        if code or errors or stopped or not text or not emb_seen or len(seen)!=48:raise RuntimeError("incomplete proof")
    finally:
      stop.set();sampler.join(timeout=2)
      if dyl is not None and dyl.poll() is None: dyl.kill();dyl.wait()
      for s in sockets:s.close()
      for f in fds:os.close(f)
      for p in paths:p.unlink(missing_ok=True)
      if ple_client:ple_client.close()
      for src in srcs:src.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--backend",type=Path,required=True);p.add_argument("--hook",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=24);p.add_argument("--cache-mb",type=int,default=180);p.add_argument("--chunk-mib",type=int,default=8);p.add_argument("--gap-kib",type=int,default=768)
    p.add_argument("--ple-row-url",help="Optional batched PLE row server (weights only; experts still stream as before)")
    p.add_argument("--overlap-stage",action="store_true");p.add_argument("--prompt",default="1+1=");p.add_argument("--tokens",type=int,default=1)
    run(p.parse_args())
