"""Pinned, read-only GGUF layout for NemoChonk Nano expert paging."""
import ctypes as C
import struct
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "qwen3.8-flash-next" / "flash177"
sys.path.insert(0, str(COMMON))
from layout import M, parse
from hf_ranges import ExactRanges

SOURCES = {
    "ud-iq2": (
        "unsloth", "230bd63684ec5070de38c6feecec8ce2767de429",
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", 26760020512,
    ),
    "ud-q2": (
        "unsloth", "230bd63684ec5070de38c6feecec8ce2767de429",
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", 38325811744,
    ),
    "mxfp4": (
        "ggml-org", "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b",
        "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", 53382640032,
    ),
}
MODEL = "NemoChonk-Nano-95B-A7B-Preview-GGUF"

def source(name):
    owner, revision, filename, size = SOURCES[name]
    return f"https://huggingface.co/{owner}/{MODEL}/resolve/{revision}/{filename}", size

def index(fetch, size):
    # Current checkpoint vocabulary metadata does not fit in the old 8 MiB assumption.
    for n in (16, 32, 64):
        raw = fetch(0, min(n*M, size))
        try:
            meta, head, tensors = parse(raw)
        except struct.error:
            if len(raw) == size:
                raise ValueError("truncated GGUF header") from None
            continue
        if head > len(raw):
            continue
        break
    else:
        raise ValueError("GGUF header exceeded the supported limit")
    if (meta.get("general.architecture"),meta.get("nemochonk.expert_count"),meta.get("nemochonk.expert_used_count")) != ("nemochonk",512,10):
        raise ValueError(f"unsupported model routing: {meta}")
    if meta.get("split.count",1)!=1 or not 0<head<size:
        raise ValueError("expected a single text GGUF")
    return meta, raw[:head], tensors, len(raw)

def plan(lib, header, tensors, size, chunk=8*M):
    if not 0<chunk<=32*M:
        raise ValueError("invalid transfer chunk")
    row=lib.ggml_row_size
    row.argtypes=[C.c_int,C.c_int64];row.restype=C.c_size_t
    routes={}; routed=[]; prev=len(header)
    for name, dims, typ, offset in sorted(tensors,key=lambda x:x[3]):
        start=len(header)+offset
        if not dims or min(dims)<=0 or start<prev:
            raise ValueError(f"invalid GGUF layout: {name}")
        rest=1
        for d in dims[1:]: rest*=d
        n=row(typ,dims[0])*rest
        if not n or start+n>size:
            raise ValueError(f"invalid tensor extent: {name}")
        prev=start+n
        if not name.endswith("_exps.weight"):
            continue
        parts=name.split(".")
        if len(parts)!=4 or parts[0]!="blk" or parts[3]!="weight" or parts[2] not in {"ffn_up_exps","ffn_down_exps"}:
            raise ValueError(f"unexpected routed tensor: {name}")
        layer=int(parts[1])
        if not 0<=layer<64 or len(dims) not in (3,4) or dims[2]!=512 or (len(dims)==4 and dims[3]!=1):
            raise ValueError(f"unsupported expert shape: {name} {dims}")
        routes.setdefault(layer,[]).append((start,n//512,name,typ))
        routed.append((start,start+n))
    if len(routes)!=28 or any(len(b)!=2 or len({n.split(".")[2] for _,_,n,_ in b})!=2 for b in routes.values()):
        raise ValueError(f"expected 28 two-tensor routed layers; found {sorted(routes)}")
    dense=[]; cur=len(header)
    for a,b in routed+[(size,size)]:
        dense.extend((l,min(a,l+chunk)) for l in range(cur,a,chunk))
        cur=b
    return routes,dense
