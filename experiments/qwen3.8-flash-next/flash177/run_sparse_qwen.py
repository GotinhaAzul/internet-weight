"""Pinned Qwen4 IQ2_S + BF16 PLE, bounded expert cache. No weights on disk.
RAM guard is sampled accounting, not a kernel budget."""
import argparse,ctypes as C,fcntl,json,os,socket,struct,subprocess,threading,time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
from urllib.request import ProxyHandler,Request,build_opener
from range_groups import group_spans
from layout import M,SIZE,URL,PLE,NAME,REV,layout,page
CAP=7_000_000_000
HTTP=build_opener(ProxyHandler({}))
cl=C.CDLL(None,use_errno=True)
cl.fallocate.argtypes=[C.c_int,C.c_int,C.c_longlong,C.c_longlong]

def emit(event,**kw):print(json.dumps(dict(event=event,**kw),ensure_ascii=False),flush=True)

def available():
 return next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
class Pager:
 def __init__(self,fd,table,pool,maxbytes,fetch=page,gap=0):
  self.fd=fd;self.tab=table;self.pool=pool;self.fetch=fetch;self.cache=OrderedDict();self.transferred=self.hits=self.misses=self.requests=0
  self.wire_bytes=0;self.gap=gap;self.limit=maxbytes;self.used=0;self.sizes={k:sum(n for _,n,*_ in v) for k,v in table.items()}
  if max(self.sizes.values())>maxbytes:raise ValueError('cache must fit at least one expert')
 def ranges(self,key):
  l,e=key
  for start,n,*_ in self.tab[l]:yield start+n*e,start+n*(e+1)
 def write(self,span):
  a,b=span;raw=self.fetch(a,b)
  if len(raw)!=b-a or os.pwrite(self.fd,raw,a)!=len(raw):raise IOError('partial range')
  return b-a
 def write_group(self,group):
  first,last=group[0][0],group[-1][1]
  raw=self.fetch(first,last)
  if len(raw)!=last-first:raise IOError('partial range')
  view=memoryview(raw)
  selected=0
  for a,b in group:
   if os.pwrite(self.fd,view[a-first:b-first],a)!=b-a:raise IOError('partial write')
   selected+=b-a
  return selected,last-first
 def ensure(self,l,ids):
  if l not in self.tab or not ids or min(ids)<0 or max(ids)>=512:raise ValueError('bad IDs')
  need={(l,e) for e in ids};missing=need.difference(self.cache);more=len(missing)*self.sizes[l]
  if len(need)*self.sizes[l]>self.limit:raise MemoryError('routed experts for this microbatch exceed the cache limit')
  for k in need.intersection(self.cache):self.cache.move_to_end(k)
  while self.used+more>self.limit:
   old,size=self.cache.popitem(last=False)
   if old in need:raise RuntimeError('evicting active expert')
   for a,b in self.ranges(old):
    if cl.fallocate(self.fd,3,a,b-a):raise OSError(C.get_errno(),'punch hole')
   self.used-=size
  if available()<850*M:raise MemoryError('low host memory')
  groups=group_spans((span for k in missing for span in self.ranges(k)),self.gap)
  for selected,received in self.pool.map(self.write_group,groups):
   self.transferred+=selected
   self.wire_bytes+=received
  self.requests+=len(groups)
  for k in sorted(missing):self.cache[k]=self.sizes[l]
  self.used+=more
  self.hits+=len(need)-len(missing);self.misses+=len(missing)
  return len(missing)
def receive(sock,n):
 out=bytearray()
 while len(out)<n:
  s=sock.recv(n-len(out))
  if not s:
   if not out:return None
   raise EOFError('truncated controller message')
  out+=s
 return out
def proc(pid):
 d={l.split(':')[0]:int(l.split()[1])*1024 for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith(('RssAnon:','RssFile:','VmSwap:'))}
 if d.get('VmSwap'):raise RuntimeError('nonzero swap')
 return d.get('RssAnon',0)+d.get('RssFile',0)
def run(a):
 backend=a.backend.resolve()
 fetch=page
 if a.http2:
  from hf_ranges import ExactRanges
  fetch=ExactRanges()
 meta,header,exp,dense=layout(C.CDLL(str(backend.parent/'libggml-base.so')),fetch)
 densebytes=len(header)+sum(b-a for a,b in dense)
 emit('layout',source=URL,ple=PLE,revision=REV,official_file_bytes=SIZE,dense_bytes=densebytes,pinned_layers=[39],quant='ISTA IQ2_S',metadata=meta,
      uncached_one_token_expert_bytes=8*sum(n for layer,rows in exp.items() if layer<40 for _,n,*_ in rows))
 if a.plan:return
 if len(Path('/proc/swaps').read_text().splitlines())!=1:raise RuntimeError('swap active')
 if a.cache_mb*10**6+densebytes+950*M>CAP or available()<densebytes+a.cache_mb*10**6+1200*M:raise ValueError('insufficient memory headroom')
 fd=os.memfd_create('iw-official-sparse',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING);os.ftruncate(fd,SIZE);fcntl.fcntl(fd,getattr(fcntl,'F_ADD_SEALS',1033),6)
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 model=out/NAME;model.symlink_to(f'/proc/self/fd/{fd}')
 pool=ThreadPoolExecutor(max_workers=a.workers);sock,child=socket.socketpair();server=None;stop=threading.Event();errors=[];reply=[];peak=[0]
 try:
  p=Pager(fd,exp,pool,a.cache_mb*10**6,fetch=fetch);t=time.monotonic()
  sent=os.pwrite(fd,header,0)
  for i in range(0,len(dense),a.workers):
   sent+=sum(pool.map(p.write,dense[i:i+a.workers]))
   if available()<900*M:raise MemoryError('low host memory during dense load')
   if i%(4*a.workers)==0:emit('dense_progress',bytes=sent,total=densebytes,seconds=time.monotonic()-t)
  if sent!=densebytes:raise RuntimeError('short dense transfer')
  emit('dense_ready',source_bytes=densebytes,allocated=os.fstat(fd).st_blocks*512,seconds=time.monotonic()-t)
  with socket.socket() as sk:sk.bind(('127.0.0.1',0));port=sk.getsockname()[1]
  base=f'http://127.0.0.1:{port}'
  env=dict(os.environ,IW_QWEN_PIN_LAST="1",IW_SPARSE_MODEL_FD=str(fd),IW_SPARSE_CONTROL_FD=str(child.fileno()),LD_PRELOAD=str(a.hook.resolve()),LD_LIBRARY_PATH=str(backend.parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
  cmd=[str(backend),'-m',str(model),'--ple',PLE,'--host','127.0.0.1','--port',str(port),'--alias','qwen4-35b-a3b-ista-web','-c','256','-t','4','-tb','4','-ngl','0','-np','1','-b','32','-ub','32','--cache-ram','0','--no-repack','--fit','off','--no-warmup','--reasoning','off']
  log=(out/'server.log').open('w',buffering=1)
  server=subprocess.Popen(cmd,pass_fds=(fd,child.fileno()),env=env,stdout=log,stderr=log);child.close()
  def watch():
   while not stop.wait(.05) and server.poll() is None:
    try:
     value=os.fstat(fd).st_blocks*512+proc(server.pid)+proc(os.getpid());peak[0]=max(peak[0],value)
     if value>CAP or available()<850*M:raise RuntimeError(f'budget exceeded: {value}')
    except FileNotFoundError:return
    except BaseException as e:errors.append(repr(e));server.kill();return
  def ask():
   try:
    for _ in range(3600):
     if server.poll() is not None:raise RuntimeError('server exited')
     try:
      with HTTP.open(base+'/health',timeout=1) as r:
       if json.load(r)['status']=='ok':break
     except OSError:pass
     time.sleep(.25)
    else:raise TimeoutError('server not ready')
    t=time.monotonic();bits=[];usage=timings=None;done=False
    request_body={'model':'qwen4-35b-a3b-ista-web','stream':True,'stream_options':{'include_usage':True},'temperature':0,'max_tokens':a.tokens}
    endpoint='/v1/chat/completions'
    if a.raw:
     endpoint='/v1/completions';request_body.update(prompt=a.prompt,stop=['\n'])
    else:request_body['messages']=[{'role':'user','content':a.prompt}]
    req=Request(base+endpoint,data=json.dumps(request_body).encode(),headers={'Content-Type':'application/json'})
    with HTTP.open(req,timeout=a.timeout) as r:
     for ln in r:
      if not ln.startswith(b'data:'):continue
      raw=ln[5:].strip()
      if raw==b'[DONE]':done=True;break
      v=json.loads(raw)
      if v.get('error'):raise RuntimeError(v['error'])
      usage=v.get('usage') or usage;timings=v.get('timings') or timings
      for item in v.get('choices',[]):
       content=item.get('text') if a.raw else item.get('delta',{}).get('content')
       if content:
        bits.append(dict(text=content,elapsed=time.monotonic()-t,expert_bytes=p.transferred,hits=p.hits,misses=p.misses));emit('content',**bits[-1])
    if not done or not usage or not bits:raise RuntimeError('incomplete SSE')
    reply.append(''.join(x['text'] for x in bits));emit('response',text=reply[-1],usage=usage,timings=timings,seconds=time.monotonic()-t)
   except BaseException as e:errors.append(repr(e))
   finally:
    if server.poll() is None:server.terminate()
  watcher=threading.Thread(target=watch,daemon=True);watcher.start();client=threading.Thread(target=ask,daemon=True);client.start();sock.settimeout(a.timeout+30);seen=set()
  while (rec:=receive(sock,40)) is not None:
   il,n=struct.unpack_from('<II',rec);ids={i for i in range(256) if rec[8+i//8]&(1<<(i%8))};miss=p.ensure(il,ids);seen.add(il);sock.sendall(b'Y');emit('route',layer=il,n_tokens=n,mask=rec[8:].hex(),active=len(ids),miss=miss,expert_bytes=p.transferred,peak_accounted=peak[0])
  client.join(10);stop.set();watcher.join()
  emit('summary',errors=errors,all_paged_layers_observed=set(range(39)).issubset(seen),source_bytes=densebytes+p.transferred,peak_bytes=peak[0],exact_arithmetic=bool(reply and reply[-1].strip().strip('.')=='42'))
  if errors or not reply or not set(range(39)).issubset(seen):raise RuntimeError('incomplete verification')
 finally:
  stop.set()
  if server and server.poll() is None:server.kill();server.wait()
  model.unlink(missing_ok=True);sock.close();child.close();pool.shutdown();os.close(fd)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--backend',type=Path,required=True);ap.add_argument('--hook',type=Path,required=True);ap.add_argument('--plan',action='store_true');ap.add_argument('--cache-mb',type=int,default=1800);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--output',type=Path,default=Path('.tmp/qwen-run'));ap.add_argument('--tokens',type=int,default=8,choices=range(1,65));ap.add_argument('--timeout',type=int,default=2400);ap.add_argument('--http2',action='store_true');ap.add_argument('--raw',action='store_true');ap.add_argument('--prompt',default='What is 17 + 25? Reply with just the number.');run(ap.parse_args())

