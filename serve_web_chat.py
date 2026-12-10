"""Serve a web-sourced Gemma Q4 from sealed anonymous RAM; Linux, text only."""
import argparse
import os
from pathlib import Path
import shutil
import sys

from web_gguf import E2B_Q4_URL, E2B_Q4_BYTES, E2B_Q4_SHA256

ROOT=Path(__file__).resolve().parent
MAPLE_REV="a4a8e256ba7c0f605576163d9b807224bb0d5300"
MAPLE_URL=("https://huggingface.co/AmSach/Gemma-4-26B-A4B-MAPLE-Sub5GB-GGUF/"
           f"resolve/{MAPLE_REV}/gemma-4-26B-A4B-MAPLE-IQ2_XXS.gguf")
MAPLE_SIZE=4_745_987_168
MAPLE_SHA256="bac3628d8a074e16015c809f963b9e6696d7329039458be386bf869c4cbdeec3"
MAPLE_ALIAS="gemma-4-26b-a4b-maple-iq2-xxs"
E2B_ALIAS="gemma-web-chat"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",help="path to a Gemma 4-capable llama-server")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--profile",choices=("gemma-e2b-q4","gemma-26b-maple"),default="gemma-e2b-q4")
    p.add_argument("--context",type=int)
    p.add_argument("--ranges",type=int,choices=range(1,17))
    a=p.parse_args()
    maple=a.profile=="gemma-26b-maple"
    context=a.context if a.context is not None else (512 if maple else 2048)
    ranges=a.ranges if a.ranges is not None else (10 if maple else 4)
    if not 1<=a.port<=65535 or a.threads<1 or context<128:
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
    url,size,digest=(MAPLE_URL,MAPLE_SIZE,MAPLE_SHA256) if maple else (E2B_Q4_URL,E2B_Q4_BYTES,E2B_Q4_SHA256)
    cmd=[sys.executable,str(ROOT/"web_gguf.py"),"--url",url,"--size",str(size),"--sha256",digest,
         "--ranges",str(ranges),"--require-no-swap","--",str(backend),
         "--host","127.0.0.1","--port",str(a.port),"-ngl","0","-np","1",
         "-c",str(context),"-t",str(a.threads),"-tb",str(a.threads),
         "-b","64" if maple else "256","-ub","32" if maple else "128",
         "--no-warmup","--reasoning","off","--alias",MAPLE_ALIAS if maple else E2B_ALIAS]
    if maple:
        cmd.extend(("--fit","off","--cache-ram","0","--no-repack","--load-mode","mmap"))
    os.execv(sys.executable,cmd)


if __name__ == "__main__":
    main()
