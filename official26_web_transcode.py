"""Experimental official Gemma 26B QAT GGUF -> TQ1_0 in anonymous RAM."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import argparse, ctypes as C, fcntl, hashlib, io, json, math, os, struct, time
from pathlib import Path
from urllib.request import Request, urlopen
from web_gguf import available_memory

REV="d1c082be9cf3c8a514acf63b8761f4b41935842e"
URL=f"https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/{REV}/gemma-4-26B_q4_0-it.gguf"
SIZE=14_439_363_584
SHA="3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"
M=2**20
FORM={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def page(off, end):
    for attempt in range(5):
        try:
            endpoint=f"{URL}?iw_full_requant={off}-{end-1}"
            req=Request(endpoint,headers={"Range":f"bytes={off}-{end-1}","Accept-Encoding":"identity"})
            with urlopen(req,timeout=40) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {off}-{end-1}/{SIZE}" or not r.geturl().startswith("https://"):
                    raise ValueError("unexpected HTTP range")
                b=r.read(end-off+1)
                if len(b)!=end-off:
                    raise EOFError("short HTTP range")
                return b
        except (OSError, EOFError):
            if attempt==4: raise
            time.sleep(attempt+1)

def pages(workers=8):
    block=32*M
    with ThreadPoolExecutor(max_workers=workers) as pool:
        spans=iter((start,min(start+block,SIZE)) for start in range(0,SIZE,block))
        q=deque()
        for _ in range(workers):
            if item:=next(spans,None):
                q.append(pool.submit(page,*item))
        while q:
            value=q.popleft().result()
            if item:=next(spans,None):
                q.append(pool.submit(page,*item))
            yield value

def align(x,a):
    return (x+a-1)//a*a

def parse(buf):
    f=io.BytesIO(buf)
    def n(t): return struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
    def s(): return f.read(n('Q')).decode()
    def skip(t,count=1):
        if t in FORM: f.seek(struct.calcsize('<'+FORM[t])*count,1)
        elif t==8:
            for _ in range(count): f.seek(n('Q'),1)
        elif t==9 and count==1:
            item=n('I'); skip(item,n('Q'))
        else: raise ValueError(f"unknown GGUF field {t}")
    assert f.read(4)==b'GGUF' and n('I')==3
    ts,ks=n('Q'),n('Q'); a=32; width_fields=[]
    for _ in range(ks):
        key,t=s(),n('I')
        if key=="general.alignment":
            a=n(FORM[t])
        elif key.startswith("gemma4.") and "expert" in key and "length" in key and t in FORM:
            off=f.tell(); val=n(FORM[t])
            if val==704: width_fields.append((off,FORM[t]))
        else: skip(t)
    if len(width_fields)!=1:
        raise ValueError(f"expected one expert intermediate width, got {width_fields}")
    tensors=[]
    for _ in range(ts):
        name=s(); nd=n('I'); shape_off=f.tell(); sh=[n('Q') for _ in range(nd)]
        type_off=f.tell(); q=n('I'); off=n('Q')
        tensors.append(dict(name=name,shape=sh,q=q,off=off,shape_at=shape_off,type_at=type_off))
    return a,align(f.tell(),a),width_fields,tensors

def lib(path):
    g=C.CDLL(str(path))
    g.ggml_row_size.argtypes=[C.c_int,C.c_int64]
    g.ggml_row_size.restype=C.c_size_t
    for name in ["dequantize_row_iq4_nl","dequantize_row_q4_0","dequantize_row_q5_K","dequantize_row_q6_K",
                 "quantize_row_tq1_0_ref","quantize_row_q2_K_ref","quantize_row_q2_0_ref"]:
        fn=getattr(g,name)
        fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int64]
        fn.restype=None
    return g

def stage(library, fd, embed_q, workers, hybrid=False):
    g=lib(library)
    tq1=g.quantize_row_tq1_0_ref
    q20=g.quantize_row_q2_0_ref
    if helper:=os.environ.get("IW_TQ1_FIT_LIB"):
        fit=C.CDLL(helper)
        tq1=fit.iw_tq1_fit
        q20=fit.iw_q20_fit
        for fn in (tq1,q20):
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int64]
            fn.restype=None
    iterator=pages(workers) if fd is not None else iter([page(0,16*M)])
    current=next(iterator); pos=0
    a,header_size,widths,tensors=parse(current)
    header=bytearray(current[:header_size])
    for off,k in widths:
        if not hybrid:
            struct.pack_into('<'+k,header,off,768)
    offsets=sorted(tensors,key=lambda t:t["off"])
    cursor=0
    for t in offsets:
        name=t["name"]; sh=t["shape"]; new=sh.copy(); q=t["q"]; new_type=q
        if name.endswith("ffn_down_exps.weight"):
            assert sh==[704,2816,128] and q in (2,20)
            if hybrid:
                new_type=42
            else:
                new[0]=768; new_type=34
        elif name.endswith("ffn_gate_up_exps.weight"):
            assert sh==[2816,1408,128] and q==2
            if not hybrid:
                new[1]=1536
            new_type=34
        elif name=="token_embd.weight":
            assert sh==[2816,262144] and q==14
            if not hybrid:
                new_type=embed_q
        elif not hybrid and q==2 and sh[0]%256==0:
            new_type=34
        t.update(new=new,new_type=new_type,out=cursor,
                 inc=g.ggml_row_size(q,sh[0])*math.prod(sh[1:]),
                 outc=g.ggml_row_size(new_type,new[0])*math.prod(new[1:]))
        struct.pack_into('<'+'Q'*len(new),header,t["shape_at"],*new)
        struct.pack_into('<IQ',header,t["type_at"],new_type,cursor)
        cursor=align(cursor+t["outc"],a)
    outsize=header_size+cursor
    if outsize>(7_200_000_000 if hybrid else 6_050_000_000):
        raise ValueError(f"transcode would exceed weight cap: {outsize}")
    if fd is None: return {"bytes":outsize,"tensor_count":len(offsets),"tq1_scale":"squared-error" if helper else "absmax","scheme":"hybrid-q2-nopad" if hybrid else "compact-tq1"}
    if (avail:=available_memory()) is not None and avail<outsize+900*M:
        raise ValueError("not enough memory for bounded transcode and native backend")
    os.ftruncate(fd,outsize)
    assert os.pwrite(fd,header,0)==len(header)
    dig=hashlib.sha256()
    next_pos=0
    def read(n):
        nonlocal current,pos,next_pos
        out=bytearray()
        while n:
            if pos==len(current):
                current=next(iterator);pos=0
            k=min(n,len(current)-pos)
            chunk=memoryview(current)[pos:pos+k]
            dig.update(chunk)
            out.extend(chunk)
            pos+=k; next_pos+=k; n-=k
        return out
    def put(b,offset):
        if os.pwrite(fd,b,offset)!=len(b): raise OSError("short memfd write")
    read(header_size)
    prev=-1
    stage_start=time.monotonic()
    for t in offsets:
        start=header_size+t["off"]
        if (gap:=start-next_pos)<0: raise ValueError("overlapping source tensors")
        read(gap)
        off=header_size+t["out"]
        sh=t["shape"]; new=t["new"]; orig=t["q"]; newq=t["new_type"]
        stride=g.ggml_row_size(orig,sh[0])
        out_stride=g.ggml_row_size(newq,new[0])
        if new==sh and newq==orig:
            items=t["inc"]
            while items:
                piece=read(min(8*M,items)); put(piece,off); off+=len(piece); items-=len(piece)
        else:
            down=new[0]!=sh[0]
            gate=new[1:]!=sh[1:]
            dequant={2:g.dequantize_row_q4_0,20:g.dequantize_row_iq4_nl,14:g.dequantize_row_q6_K}[orig]
            quant={34:tq1,10:g.quantize_row_q2_K_ref,42:q20}[newq]
            groups=sh[2]*2 if gate else 1
            rows=704 if gate else math.prod(sh[1:])
            step=min(256,max(1,2*M//(4*new[0])))
            floats=(C.c_float*(sh[0]*step))()
            pad=(C.c_float*(new[0]*step))() if down else None
            for _ in range(groups):
                for i in range(0,rows,step):
                    k=min(step,rows-i)
                    b=read(k*stride); src=(C.c_ubyte*len(b)).from_buffer(b)
                    dequant(src,floats,k*sh[0])
                    fdata=floats
                    if down:
                        for j in range(k):
                            C.memmove(C.addressof(pad)+j*new[0]*4,C.addressof(floats)+j*sh[0]*4,sh[0]*4)
                        fdata=pad
                    dst=bytearray(k*out_stride)
                    quant(fdata,(C.c_ubyte*len(dst)).from_buffer(dst),k*new[0])
                    put(dst,off); off+=len(dst)
                if gate:
                    # TQ1_0 zeros may be represented by zero block scales.
                    off+=64*out_stride
        tick=next_pos//(256*M)
        if tick>prev:
            prev=tick
            print(json.dumps({"iw_event":"transcode","source_bytes":next_pos,"output_offset":off,"checkpoint_bytes":SIZE,"elapsed_s":time.monotonic()-stage_start}),flush=True)
    while next_pos<SIZE:
        read(min(8*M,SIZE-next_pos))
    if dig.hexdigest()!=SHA: raise ValueError("source SHA-256 mismatch")
    return {"bytes":outsize,"tensor_count":len(offsets),"tq1_scale":"squared-error" if helper else "absmax","scheme":"hybrid-q2-nopad" if hybrid else "compact-tq1"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--embed-tq1",action="store_true")
    p.add_argument("--plan",action="store_true")
    p.add_argument("--hybrid",action="store_true",help="diagnostic above 6 GB: keep official dense and embedding weights, no expert padding")
    p.add_argument("backend",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if len(Path("/proc/swaps").read_text().splitlines())!=1:
        p.error("swap must be disabled")
    cmd=a.backend[1:] if a.backend[:1]==["--"] else a.backend
    if not a.plan and not cmd: p.error("missing backend")
    started=time.monotonic()
    fd=None if a.plan else os.memfd_create("internet-weight-gguf",os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
    try:
        result=stage(a.library,fd,34 if a.embed_tq1 else 10,1 if a.plan else 8,a.hybrid)
        print(json.dumps({"iw_event":"plan" if a.plan else "transcode_ready",**result,"cold_s":time.monotonic()-started}),flush=True)
        if a.plan: return
        fcntl.fcntl(fd,getattr(fcntl,"F_ADD_SEALS",1033),15)
        os.set_inheritable(fd,True)
        os.execv(cmd[0],[cmd[0],"-m",f"/proc/self/fd/{fd}",*cmd[1:]])
    finally:
        if fd is not None: os.close(fd)

if __name__=="__main__": main()
