"""Pinned native Q4 matmuls with a real partial-file, local cache and HTTP miss path."""
from contextlib import contextmanager
from dataclasses import dataclass
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit

from gemma_hybrid_layout import Origin, RangeStore
from pager import Pager
from run import SplitStore, local_weight_plan, prime_weights
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
SLAB=32*18
SPAN=128*SLAB
N=2*SPAN

def weights(expert, stage):
    data=bytearray()
    for row in range(32):
        data += struct.pack('<e',(1+expert+stage)/128.0)
        packed=bytearray([0x88]*16)
        packed[row%16]+=1 if row<16 else 16
        data+=packed
    return data

@dataclass(frozen=True)
class Asset:
    url: str
    size: int
    sha: str

@dataclass(frozen=True)
class Matrix:
    base: int
    def expert_span(self,i):
        if not 0<=i<128:
            raise ValueError('out-of-bounds expert')
        return (self.base+i*SLAB,SLAB)

@contextmanager
def origin_serving(payload):
    history=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            if urlsplit(self.path).path!='/model.gguf':
                self.send_error(404)
                return
            left,right=map(int,self.headers['Range'].removeprefix('bytes=').split('-'))
            history.append((left,right+1))
            self.send_response(206)
            self.send_header('Content-Range',f'bytes {left}-{right}/{len(payload)}')
            self.send_header('Content-Length',str(right-left+1))
            self.end_headers()
            self.wfile.write(payload[left:right+1])
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as srv:
        t=threading.Thread(target=srv.serve_forever,daemon=True)
        t.start()
        try:
            yield Origin(Asset(f'http://127.0.0.1:{srv.server_port}/model.gguf',N,
                               hashlib.sha256(payload).hexdigest()),allow_loopback=True),history
        finally:
            srv.shutdown()
            t.join()

def test(backend):
    runtime=backend/'llama-completion'
    env={k:v for k,v in os.environ.items() if not k.startswith('IW_') and k!='LD_PRELOAD'}
    env.update(LD_LIBRARY_PATH=str(backend),IW_BIN=str(backend))
    version=subprocess.run([str(runtime),'--version'],env=env,capture_output=True,text=True,check=True)
    if '90cbf22e9' not in version.stdout+version.stderr:
        raise ValueError('native fixture requires pinned b13046 library ABI')
    headers=HERE.parent/'qwen3.8-flash-next/headers'
    payload=b''.join(weights(e,s) for s in (0,1) for e in range(128))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        code,hook=root/'fixture',root/'gemma.so'
        compiler=['cc','-O2','-Wall','-Wextra','-Werror','-I',str(headers)]
        subprocess.run(compiler+[str(HERE/'test_native.c'),'-L'+str(backend),'-lggml','-lggml-base','-o',str(code)],check=True)
        subprocess.run(compiler+['-shared','-fPIC',str(HERE/'gemma_pager.c'),'-ldl','-o',str(hook)],check=True)

        def compute(mode=None,store=None):
            with tempfile.TemporaryFile(dir=root) as model:
                fd=model.fileno()
                os.ftruncate(fd,N)
                parent,child=socket.socketpair()
                with parent,child:
                    parent.settimeout(8)
                    export=env|dict(IW_GEMMA_MODEL_FD=str(fd),IW_GEMMA_CONTROL_FD=str(child.fileno()))
                    if mode:
                        export['LD_PRELOAD']=str(hook)
                        assert os.fstat(fd).st_blocks==0
                    else:
                        assert os.pwrite(fd,payload,0)==N
                    with subprocess.Popen([str(code)],env=export,pass_fds=(fd,child.fileno()),
                                          stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
                        child.close()
                        stats={}
                        if mode:
                            pager=Pager(fd,{(0,'gate_up'):Matrix(0),(0,'down'):Matrix(SPAN)},store.read,mode)
                            try:
                                pager.serve(parent)
                            except BaseException:
                                proc.kill()
                                raise
                            stats=dict(pager.stats)
                        out,log=proc.communicate(timeout=8)
                        assert proc.returncode==0 and len(out)==1024 and any(out),log.decode(errors='replace')
                        if mode:
                            assert stats['expert_ops']==2 and stats['route_events']==1
                        return out,stats

        expected,_=compute()
        results=[]
        for mode in ('sync','overlap'):
            with origin_serving(payload) as (source,history):
                disk=root/mode
                with RangeStore(source,disk,disk_budget=16*SLAB,ram_budget=0) as warm:
                    for e in range(92,100):
                        warm.read(e*SLAB,SLAB)
                history.clear()
                with RangeStore(source,disk,disk_budget=16*SLAB,ram_budget=0) as store:
                    got,stats=compute(mode,store)
                    assert got==expected
                    assert sorted(history)==[(SPAN+e*SLAB,SPAN+(e+1)*SLAB) for e in range(92,100)],history
                    assert store.stats['disk_hits']==8 and store.stats['origin_reads']==8,store.stats
                    results.append(dict(mode=mode,parity=True,http_body_bytes=8*SLAB,**stats))
        with origin_serving(payload) as (source,history):
            disk=root/'75-percent'
            layout=SimpleNamespace(size=N,expert_count=128,experts={(0,'gate_up'):Matrix(0),(0,'down'):Matrix(SPAN)})
            keys, total=local_weight_plan(layout,0)
            assert total==N*3//4 and len(keys)==192
            assert len(set(keys))==len(keys)
            with RangeStore(source,disk,disk_budget=total) as warm, ThreadPoolExecutor(max_workers=4) as pool:
                prime_weights(warm,keys,pool)
                assert warm.stats['disk_bytes']==total and warm.stats['disk_evictions']==0
                assert sorted(history)==[(off,off+n) for off,n in keys]
            history.clear()
            with RangeStore(source,disk,disk_budget=total) as local, RangeStore(source) as remote:
                got,stats=compute('overlap',SplitStore(local,remote,keys))
                assert got==expected
                assert sorted(history)==[(base+e*SLAB,base+(e+1)*SLAB) for base in (0,SPAN) for e in range(96,100)]
                assert local.stats['disk_hits']==8 and local.stats['origin_reads']==0 and remote.stats['disk_bytes']==0
                assert local.stats['disk_bytes']==total
                results.append(dict(mode='overlap_75',parity=True,http_body_bytes=remote.stats['origin_bytes'],
                                    preloaded_bytes=total,remote_persisted_bytes=remote.stats['disk_bytes'],**stats))
        return dict(scope='synthetic Q4_0 weights, native pinned ggml matmuls, real disk cache and loopback HTTP; not Gemma inference',
                    parity_bytes=len(expected),output_sha256=hashlib.sha256(expected).hexdigest(),runs=results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend-dir',type=Path,required=True)
    print(json.dumps(test(p.parse_args().backend_dir.resolve(strict=True)),indent=2))
