"""Serve a web-sourced Gemma Q4 from sealed anonymous RAM; Linux, text only."""
import argparse
import os
from pathlib import Path
import shutil
import sys

from web_gguf import E2B_Q4_URL, E2B_Q4_BYTES, E2B_Q4_SHA256

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",help="path to a Gemma 4-capable llama-server")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--ranges",type=int,default=4,choices=range(1,17))
    a=p.parse_args()
    if not 1<=a.port<=65535 or a.threads<1 or a.context<128:
        p.error("invalid port, thread count or context")
    if a.backend:
        backend=Path(a.backend).resolve()
    else:
        candidates=[ROOT/".llama.cpp"/"build"/"bin"/"llama-server"]
        if binary:=shutil.which("llama-server"):
            candidates.append(Path(binary))
        backend=next((c for c in candidates if c.is_file()),candidates[0])
    if not backend.is_file() or not os.access(backend,os.X_OK):
        p.error("llama-server não encontrado; instale uma versão com suporte ao Gemma 4 ou use --backend")
    # -ngl 0 makes memory measurements comparable, -np 1 bounds the KV
    # cache, and no mmap override means the sealed memfd is mapped in place.
    cmd=[sys.executable,str(ROOT/"web_gguf.py"),"--url",E2B_Q4_URL,
         "--size",str(E2B_Q4_BYTES),"--sha256",E2B_Q4_SHA256,
         "--ranges",str(a.ranges),"--require-no-swap","--",str(backend),
         "--host","127.0.0.1","--port",str(a.port),"-ngl","0","-np","1",
         "-c",str(a.context),"-t",str(a.threads),"-tb",str(a.threads),
         "-b","256","-ub","128","--no-warmup","--reasoning","off","--alias","gemma-web-chat"]
    os.execv(sys.executable,cmd)


if __name__ == "__main__":
    main()
