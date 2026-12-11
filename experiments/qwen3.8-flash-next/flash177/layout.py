"""Pinned layout for Qwen3-Next-80B-A3B-Instruct IQ2_M; no persistent weight files."""
import io,struct,math,ctypes as C,time
from urllib.request import Request,urlopen

M=2**20
REV="c07b9268d97d8ba09d0529980627f3bd70f5f90a"
REPO=f"https://huggingface.co/bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF/resolve/{REV}"
NAME="Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_M.gguf"
URL=f"{REPO}/{NAME}"
PLE=None
SIZE=26_098_608_608
TYPES={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}

def page(a,b):
    for attempt in range(5):
        try:
            req=Request(f"{URL}?iwq={a}-{b-1}",headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity"})
            with urlopen(req,timeout=45) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b-1}/{SIZE}" or not r.geturl().startswith("https://"):
                    raise ValueError("incorrect weight range")
                if r.headers.get("Content-Encoding","identity")!="identity":
                    raise ValueError("unexpected encoded weight range")
                data=r.read(b-a+1)
                if len(data)!=b-a:
                    raise EOFError("incomplete range")
                return data
        except (OSError,EOFError):
            if attempt==4: raise
            time.sleep(2+attempt)
def parse(buf):
    f=io.BytesIO(buf)
    def n(t): return struct.unpack("<"+t,f.read(struct.calcsize("<"+t)))[0]
    def s(): return f.read(n("Q")).decode()
    def skip(t,count=1):
        if t in TYPES: f.seek(struct.calcsize("<"+TYPES[t])*count,1)
        elif t==8:
            for _ in range(count): f.seek(n("Q"),1)
        elif t==9 and count==1:
            kind=n("I");skip(kind,n("Q"))
        else: raise ValueError(f"unknown GGUF field {t}")
    if f.read(4)!=b"GGUF" or n("I")!=3: raise ValueError("unsupported GGUF")
    count,met=n("Q"),n("Q")
    meta={}
    for _ in range(met):
        key,t=s(),n("I")
        if key=="general.architecture": meta[key]=s()
        elif key=="general.alignment" or key.startswith("split.") or key.endswith((".expert_count",".expert_used_count",".block_count",".nextn_predict_layers")):
            meta[key]=n(TYPES[t])
        else:skip(t)
    tensors=[]
    for _ in range(count):
        name=s();dim=n("I");shape=tuple(n("Q") for _ in range(dim));q=n("I");off=n("Q")
        tensors.append((name,shape,q,off))
    align=meta.get("general.alignment",32)
    hd=(f.tell()+align-1)//align*align
    return meta,hd,tensors
def layout(g,fetch=page):
    g.ggml_row_size.argtypes=[C.c_int,C.c_int64]
    g.ggml_row_size.restype=C.c_size_t
    whole=fetch(0,16*M)
    meta,hd,tensors=parse(whole)
    layers=meta[meta["general.architecture"]+".block_count"]
    experts=meta[meta["general.architecture"]+".expert_count"]
    topk=meta[meta["general.architecture"]+".expert_used_count"]
    if (layers,experts,topk)!=(48,512,10):
        raise ValueError(f"unsupported routing {meta}")
    expert={l:[] for l in range(layers)}
    intervals=[]
    pinned=set()
    for name,shape,q,off in tensors:
        if not name.endswith("_exps.weight"):
            continue
        if len(shape)!=3 or shape[2]!=experts:
            raise ValueError(f"unsupported expert layout {name} {shape}")
        l=int(name.split(".")[1])
        stride=g.ggml_row_size(q,shape[0])*shape[1]
        start=hd+off
        expert[l].append((start,stride,name,q))
        if l not in pinned: intervals.append((start,start+experts*stride))
    assert all(len(x) in (2,3) for x in expert.values())
    head_end=hd
    complement=[]
    for a,b in sorted(intervals)+[(SIZE,SIZE)]:
        if not head_end<=a<=b<=SIZE:raise ValueError("overlapping GGUF expert ranges")
        complement.extend((x,min(a,x+24*M)) for x in range(head_end,a,24*M))
        head_end=b
    return meta,whole[:hd],expert,complement
