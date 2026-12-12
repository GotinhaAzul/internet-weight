"""Integration checks for sparse local writes, exact HTTP, and stream timing."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading

import httpx

from chat_probe import probe
from ple_rows import PLEClient, Table, make_server, open_verified, PATH, REQ
from run_flash import memfd
from run_ple_only import supply

TABLE_SIZE=14

def check_transport(root):
    # HG: bytes 0–1 are a fictitious two-byte header, then 3 four-byte rows.
    fixture=b'HGaaaabbbbcccc'
    table=Table(hashlib.sha256(fixture).hexdigest(),3,4,2,len(fixture))
    path=root/'fixture.bin'
    path.write_bytes(fixture)
    try:
        open_verified(path, Table('0'*64,3,4,2,len(fixture)))
    except ValueError:
        pass
    else:
        raise AssertionError('Unverified bytes were accepted')
    with open_verified(path,table) as f, make_server(f,table,token='fixture-token') as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url=f'http://127.0.0.1:{server.server_port}'
        try:
            with PLEClient(url,table,'fixture-token') as c:
                assert c.fetch([2,0])==b'ccccaaaa'
                h={'Authorization':'Bearer fixture-token','Content-Type':REQ,'X-PLE-Table':table.identity}
                assert c.client.post(url+PATH,content=struct.pack('<I',12),headers=h).status_code==400
                assert c.client.post(url+PATH,content=struct.pack('<2I',1,1),headers=h).status_code==400
                assert c.client.post(url+PATH,content=b'foo',headers=h).status_code==400
                assert c.client.post(url+PATH,content=struct.pack('<I',0),headers=h|{'X-PLE-Table':'wrong'}).status_code==409
                assert c.client.post(url+PATH,content=struct.pack('<I',0),headers=h|{'Authorization':'wrong'}).status_code==401
                p1,p2=socket.socketpair()
                with p1,p2,os.fdopen(memfd('ple-flow-fixture',table.size),'rb') as local:
                    th=threading.Thread(target=supply,args=(p1,local.fileno(),table,c,8192),daemon=True)
                    th.start()
                    p2.settimeout(5)
                    before=dict(c.stats)
                    p2.sendall(struct.pack('<4I',3,2,0,0))
                    assert p2.recv(1)==b'Y'
                    assert os.pread(local.fileno(),4,table.start)==b'aaaa'
                    assert os.pread(local.fileno(),4,table.start+4)==bytes(4)
                    assert os.pread(local.fileno(),4,table.start+8)==b'cccc'
                    p2.sendall(struct.pack('<3I',2,2,0))
                    assert p2.recv(1)==b'Y'
                    p2.shutdown(socket.SHUT_WR)
                    th.join(3)
                    assert not th.is_alive()
                    assert {k:c.stats[k]-before[k] for k in before}=={
                        'requests':1,'request_body_bytes':8,'response_body_bytes':8}
        finally:
            server.shutdown()


def check_native_hook(root):
    here=Path(__file__).resolve().parent
    headers=here.parent/'headers'
    src=here/'ple_hook_fixture.c'
    mock=root/'libmock.so'
    pager=root/'pager.so'
    program=root/'probe'
    def cc(*args):
        subprocess.run(['cc','-D_GNU_SOURCE','-Werror','-I',str(headers),*(str(a) for a in args)],check=True)
    cc('-shared','-fPIC','-DIW_FIXTURE_BACKEND',src,'-o',mock)
    # The pager already defines _GNU_SOURCE at its source top.
    subprocess.run(['cc','-Werror','-I',str(headers),'-shared','-fPIC',str(here/'qwen_expert_pager.c'),
                    '-ldl','-o',str(pager)],check=True)
    cc(src,'-L'+str(root),'-Wl,-rpath,'+str(root),'-lmock','-o',program)
    fixture=b'HGaaaabbbbcccc'
    table=Table(hashlib.sha256(fixture).hexdigest(),3,4,2,len(fixture))
    path=root/'fixture.bin'
    with open_verified(path,table) as f, make_server(f,table) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with PLEClient(f'http://127.0.0.1:{server.server_port}',table) as c:
                for broken in (False,True):
                    parent,child=socket.socketpair()
                    with parent,child,os.fdopen(memfd('native-pager-fixture',table.size),'rb') as local:
                        fd=local.fileno()
                        env=dict(os.environ,LD_PRELOAD=str(pager),
                                 IW_PLE_MODEL_FD=str(fd),IW_PLE_CONTROL_FD=str(child.fileno()))
                        env.pop('IW_SPARSE_CONTROL_FD',None)
                        argv=[str(program)]+(['no-prefetch'] if broken else [])
                        with subprocess.Popen(argv,env=env,pass_fds=(fd,child.fileno()),stderr=subprocess.PIPE) as proc:
                            child.close()
                            parent.settimeout(5)
                            supply(parent,fd,table,c,8192)
                            _, err=proc.communicate(timeout=4)
                            if broken:
                                assert proc.returncode==86 and b'PLE gather without remote row supply' in err, err
                            else:
                                assert proc.returncode==0 and b'IW_PLE rows=3' in err, err
        finally:
            server.shutdown()



def check_page_window(root):
    if os.sysconf('SC_PAGE_SIZE') != 4096:
        raise RuntimeError('The native window fixture assumes Linux 4 KiB pages.')
    fixture=b'H'*192+bytes(1+(row+j)%251 for row in range(128) for j in range(90))
    table=Table(hashlib.sha256(fixture).hexdigest(),128,90,192,len(fixture))
    path=root/'window.bin'
    path.write_bytes(fixture)
    with open_verified(path,table) as f, make_server(f,table) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with PLEClient(f'http://127.0.0.1:{server.server_port}',table) as c:
                for overlap in (False,True):
                    before=dict(c.stats)
                    parent,child=socket.socketpair()
                    with parent,child,os.fdopen(memfd('native-page-window',table.size),'rb') as local:
                        fd=local.fileno()
                        os.pwrite(fd,fixture[:table.start],0)
                        env=dict(os.environ,LD_PRELOAD=str(root/'pager.so'),
                                 IW_PLE_MODEL_FD=str(fd),IW_PLE_CONTROL_FD=str(child.fileno()),
                                 IW_PLE_PAGE_WINDOW='1')
                        env.pop('IW_SPARSE_CONTROL_FD',None)
                        prog=[str(root/'probe'),'window-overlap' if overlap else 'window']
                        with subprocess.Popen(prog,env=env,pass_fds=(fd,child.fileno()),stderr=subprocess.PIPE) as proc:
                            child.close()
                            parent.settimeout(5)
                            supply(parent,fd,table,c,8192,evict=True)
                            _,err=proc.communicate(timeout=4)
                            assert os.fstat(fd).st_blocks*512==8192
                            if overlap:
                                assert proc.returncode==86 and b'before previous gather completed' in err, err
                                assert c.stats['requests']-before['requests']==1
                            else:
                                assert proc.returncode==0 and err.count(b'IW_PLE rows=3')==64, err
                                assert c.stats['requests']-before['requests']==64
                                assert c.stats['response_body_bytes']-before['response_body_bytes']==65*90
                                # Row 43's first 34 bytes share the permanent header page.
                                assert os.pread(fd,56,4096)==bytes(56)
                                assert os.pread(fd,90,9192)==fixture[9192:9282]
        finally:
            server.shutdown()


def check_probe():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert not request['cache_prompt'] and request['return_tokens']
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            events=[{'content':'', 'tokens':[1],'stop':False},{'content':'a','tokens':[2],'stop':False}]
            if request['prompt']=='good':
                events.extend({'content':'b','tokens':[i],'stop':False} for i in range(3,35))
            # Final aggregate must not be used to count post-first-token IDs.
            events.append({'content':'','tokens':list(range(40)), 'stop':True,'timings':{'predicted_n':len(events)}})
            for e in events:
                self.wfile.write(('data: '+json.dumps(e)+'\n\n').encode())
        def log_message(self,*args):
            pass
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with httpx.Client(trust_env=False) as client:
                base=f'http://127.0.0.1:{server.server_port}'
                good=probe(client,base,'good',5)
                bad=probe(client,base,'bad',5)
                assert good['met_chat_target'] and good['later_ids']==32 and good['token_ids_observed']==34, good
                assert not bad['met_chat_target'] and bad['token_ids_observed']==2 and bad['later_ids']==0, bad
        finally:
            server.shutdown()


if __name__=='__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        check_transport(Path(tmp))
        check_native_hook(Path(tmp))
        check_page_window(Path(tmp))
    check_probe()
    print('PLE transport + client controller integration passed; warm cache, byte order, rejected IDs/identity/auth, native gather guard, bounded page-window replay, and SSE token gate.')
