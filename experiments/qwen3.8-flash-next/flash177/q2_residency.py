"""Inspect Linux file-page residency for the pinned Qwen Q2_0 CPU-offload plan."""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time

from audit_q2_placement import CORE_SIZE, EXPERT_PATTERN, LAYER, FETCH, audit
from layout import parse

HEADER_SHA256='bf118cd5acbabeae0459b52a6b8cb94cc00acbf89b39fb72b337975331abefb9'
MIB=1024**2


def page_vector(fd, size):
    """File-cache bitmap. This maps PROT_NONE and does not touch model pages."""
    libc=C.CDLL(None,use_errno=True)
    libc.mmap.argtypes=(C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_int,C.c_int64)
    libc.mmap.restype=C.c_void_p
    libc.mincore.argtypes=(C.c_void_p,C.c_size_t,C.POINTER(C.c_ubyte))
    libc.mincore.restype=C.c_int
    libc.munmap.argtypes=(C.c_void_p,C.c_size_t)
    libc.munmap.restype=C.c_int
    page=os.sysconf('SC_PAGE_SIZE')
    vector=(C.c_ubyte*((size+page-1)//page))()
    mapping=libc.mmap(None,size,0,1,fd,0)  # Linux PROT_NONE, MAP_SHARED
    if mapping==C.c_void_p(-1).value:
        code=C.get_errno()
        raise OSError(code,os.strerror(code))
    try:
        if libc.mincore(mapping,size,vector):
            code=C.get_errno()
            raise OSError(code,os.strerror(code))
    finally:
        libc.munmap(mapping,size)
    # Only the low bit is defined by mincore.
    return bytes(vector).translate(bytes((i & 1 for i in range(256))))


def groups(prefix, lib, cpu_moe_layers, page):
    meta,header,entries=parse(prefix)
    if hashlib.sha256(prefix[:header]).hexdigest()!=HEADER_SHA256:
        raise ValueError('Expected the exact pinned Q2_0 core header.')
    audit(prefix,lib)
    spans={'host_embedding':[],'host_experts':[],'cuda_intended_file_pages':[]}
    for name,shape,q,offset in entries:
        a=header+offset
        b=a+lib.ggml_row_size(q,shape[0])*math.prod(shape[1:])
        layer=LAYER.match(name)
        if name=='token_embd.weight':
            group='host_embedding'
        elif layer and int(layer[1])<cpu_moe_layers and EXPERT_PATTERN.search(name):
            group='host_experts'
        else:
            group='cuda_intended_file_pages'
        spans[group].append((a//page,(b+page-1)//page))
    return spans


def summarize(vector, ranges, page):
    """Count a page once per group, including shared boundary pages."""
    merged=[]
    for lo,hi in sorted(ranges):
        if merged and lo<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    n=sum(hi-lo for lo,hi in merged)
    hot=sum(vector[lo:hi].count(1) for lo,hi in merged)
    return {'mapped_pages':n,'resident_pages':hot,'nonresident_pages':n-hot,
            'resident_mib':round(hot*page/MIB,4),
            'resident_fraction':round(hot/n,8) if n else None}


def inspect_file(path, lib, cpu_moe_layers, *, fixture=False):
    page=os.sysconf('SC_PAGE_SIZE')
    with path.open('rb') as f:
        st=os.fstat(f.fileno())
        if st.st_size!=CORE_SIZE or not stat.S_ISREG(st.st_mode):
            raise ValueError('Expected a regular file of the pinned Q2_0 core size.')
        if st.st_uid!=os.geteuid():
            raise PermissionError('Use the core as its owner: Linux may mask residency for other users.')
        # Explicitly keep sparse fixtures out of production classification.
        if not fixture and st.st_blocks*512<st.st_size:
            raise ValueError('Sparse/compressed core backing; cannot verify a complete regular shard.')
        started=time.monotonic()
        bitmap=page_vector(f.fileno(),st.st_size)
        scan=time.monotonic()-started
        prefix=f.read(2*FETCH)
    spans=groups(prefix,lib,cpu_moe_layers,page)
    return {'scope':'Q2_0 file page-cache snapshot; GPU-intended file pages are not VRAM residency.',
            'fixture':fixture,'cpu_moe_layers':cpu_moe_layers,'page_bytes':page,'snapshot_s':scan,
            'regions':{k:summarize(bitmap,v,page) for k,v in spans.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core',type=Path,required=True)
    p.add_argument('--libggml-base',type=Path,required=True)
    p.add_argument('--cpu-moe-layers',type=int,default=36)
    a=p.parse_args()
    if not 0<=a.cpu_moe_layers<=48:
        p.error('The expert override must be between 0 and 48 layers.')
    print(json.dumps(inspect_file(a.core,C.CDLL(str(a.libggml_base.resolve(strict=True))),
                                  a.cpu_moe_layers),indent=2))


if __name__=='__main__':
    main()
