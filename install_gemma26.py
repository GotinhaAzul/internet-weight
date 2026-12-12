#!/usr/bin/env python3
"""Install the pinned Gemma 26B Q4_0 and run a local first-token smoke."""
import argparse
from dataclasses import dataclass
import fcntl
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic, sleep
from urllib.request import Request, urlopen

GIB=1024**3
ROOT=Path(__file__).resolve().parent
RELEASE="https://github.com/ggml-org/llama.cpp/releases/download/b13046/"
HF="https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/9cf8c8db0f83fb4582f15381f8fb1a7c1b0b9ca2/"
CHUNK=64*1024**2


@dataclass(frozen=True)
class Asset:
    url: str
    name: str
    size: int
    sha: str


def asset(base, name, size, sha):
    return Asset(base+name,name,size,sha)


MODEL=asset(HF,"gemma-4-26B-A4B-it-Q4_0.gguf",14618145824,
    "d208665ab1cd3a69f7a9a4bc59430e8448c8093d9b06334f566ac59d6d504a03")
CPU=asset(RELEASE,"llama-b13046-bin-ubuntu-x64.tar.gz",23820334,
    "a54bf0b79e28349f5a4e4bbe35b5ac8eb172823583cb96fce0eb9d04e3bbedef")
CUDA=asset(RELEASE,"llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz",230299828,
    "c17a4621698c108bf6def3973a860df638328efb61687258a4657ab1929ed02a")
CUDART=asset(RELEASE,"cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz",594379619,
    "f14d7d89f818fed28e4b74e575c772d1015482d21a82685c4b44f482590aa2ac")


def log(s):
    print(s,file=sys.stderr,flush=True)


def checked(path, spec):
    if not path.is_file() or path.stat().st_size!=spec.size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()==spec.sha


def seek_bytes(spec, offset, end):
    # HF redirects are cached by URL as well as Range. Use a stable per-range query.
    suffix=f"?iw_bytes={offset}-{end}" if spec.url.startswith(HF) else ""
    request=Request(spec.url+suffix,headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity",
                                          "User-Agent":"internet-weight/gemma26-q4"})
    f=urlopen(request,timeout=45)
    try:
        if f.headers.get("Content-Encoding","identity")!="identity":
            raise OSError("unexpected compressed range")
        if f.status==206:
            if f.headers.get("Content-Range")!=f"bytes {offset}-{end}/{spec.size}":
                raise OSError("upstream returned a different range")
        elif (f.status!=200 or offset!=0 or end+1!=spec.size or
              f.headers.get("Content-Length")!=str(spec.size)):
            raise OSError("upstream did not honor the requested range")
        return f
    except BaseException:
        f.close()
        raise


def download(spec, directory, *, target=None, offline=False, progress=True):
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/spec.name
    part=dest.with_name(dest.name+".partial")
    goal=spec.size if target is None else min(target,spec.size)
    if dest.exists():
        if not checked(dest,spec):
            raise ValueError(f"Existing file did not match the pinned SHA-256: {dest}. Move it aside first.")
        if progress:
            log(f"Verified local {spec.name}.")
        return dest
    if offline:
        raise ValueError(f"Offline: missing a verified local {spec.name}. Run once without --offline.")
    offset=part.stat().st_size if part.exists() else 0
    if offset>spec.size:
        raise ValueError(f"Partial file is too large: {part}. Move it aside first.")
    if max(0,goal-offset)+64*1024**2 > shutil.disk_usage(directory).free:
        raise ValueError(f"Not enough free disk in {directory}. Choose a larger --dir or --stage-gib.")
    last=monotonic()
    with part.open("ab") as out:
        while offset<goal:
            end=min(goal,offset+CHUNK)-1
            for attempt in range(3):
                initial=offset
                try:
                    with seek_bytes(spec,offset,end) as src:
                        while offset<=end:
                            data=src.read(min(1024**2,end+1-offset))
                            if not data:
                                raise OSError("short range")
                            out.write(data)
                            offset+=len(data)
                        if src.read(1):
                            raise OSError("range was longer than requested")
                    break
                except (OSError,HTTPException):
                    # Keep only complete, validated-range writes. Re-running resumes there.
                    out.flush()
                    out.truncate(initial)
                    offset=initial
                    if attempt==2:
                        raise
                    sleep(attempt+1)
            if progress and (offset==goal or monotonic()-last>=2):
                log(f"{spec.name}: {offset/GIB:.2f}/{goal/GIB:.2f} GiB")
                last=monotonic()
    if goal<spec.size:
        return part
    if not checked(part,spec):
        raise ValueError(f"SHA-256 did not match. No execution. Move aside {part} and download again.")
    part.replace(dest)
    return dest


def runtime(assets, directory, offline=False):
    name="cuda12" if len(assets)>1 else "cpu"
    bins=directory/"runtimes"
    place=bins/name
    stamp=place/".release-sha256"
    expected="\n".join(a.sha for a in assets)+"\n"
    if not stamp.is_file():
        if offline:
            raise ValueError(f"Offline: {name} runtime is not installed.")
        bins.mkdir(parents=True,exist_ok=True)
        archives=[download(a,bins/"archives") for a in assets]
        with tempfile.TemporaryDirectory(prefix="extract-",dir=bins) as temp:
            stage=Path(temp)/name
            stage.mkdir()
            for p in archives:
                with tarfile.open(p,"r:gz") as archive:
                    archive.extractall(stage,filter="data")
            (stage/stamp.name).write_text(expected)
            if place.exists():
                raise ValueError(f"Runtime folder already exists without an install receipt: {place}.")
            stage.rename(place)
    if stamp.read_text()!=expected:
        raise ValueError(f"Installed runtime receipt does not match b13046: {place}.")
    candidates=[p for p in place.rglob("llama-completion") if p.is_file() and os.access(p,os.X_OK)]
    if len(candidates)!=1:
        raise ValueError("The runtime does not contain exactly one executable llama-completion.")
    binary=candidates[0]
    env={k:v for k,v in os.environ.items() if not k.startswith("LLAMA_ARG_")
         and k not in {"LD_PRELOAD","LD_LIBRARY_PATH"}}
    libdirs={p.parent for p in place.rglob("lib*.so*")}
    env["LD_LIBRARY_PATH"]=os.pathsep.join(str(p) for p in [binary.parent,*sorted(libdirs-{binary.parent})])
    version=subprocess.run([str(binary),"--version"],env=env,capture_output=True,text=True,timeout=20)
    if version.returncode or "90cbf22e9" not in version.stdout+version.stderr:
        detail=(version.stderr or version.stdout).strip().splitlines()[-1:]
        raise ValueError(f"Could not start the pinned {name} backend. {' '.join(detail)}")
    return binary,env


def nvidia():
    exe=shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        r=subprocess.run([exe,"-L"],capture_output=True,text=True,timeout=5)
        return r.returncode==0 and "GPU " in r.stdout
    except (OSError,subprocess.TimeoutExpired):
        return False


def first_token(binary,env,weights,device,threads,n_cpu_moe=0):
    cmd=[str(binary),"-m",str(weights),"-p","1+1=",
         "-n","8","-c","1024","-t",str(threads),"--no-warmup","--simple-io",
         "--no-display-prompt","-no-cnv","--temp","0"]
    if device=="cpu":
        cmd += ["-ngl","0"]
    elif n_cpu_moe:
        cmd += ["-ngl","99","--n-cpu-moe",str(n_cpu_moe)]
    else:
        cmd += ["--fit","on","--fit-target","2048","--fit-ctx","1024"]
    log(f"Generating up to eight tokens locally ({device}); no model data will be fetched from the web.")
    started=monotonic()
    with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE) as child:
        first=None
        output=bytearray()
        for raw in iter(lambda:child.stdout.read(1),b""):
            output.extend(raw)
            if first is None and raw.strip():
                first=monotonic()-started
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()
        if child.wait()!=0:
            return child.returncode
    if first is None or bytes(output).strip().lower() in (b"[end of text]", b"[end of turn]"):
        raise ValueError("The backend produced no visible token.")
    log(f"First visible output after {first:.2f} s from backend launch (including model load).")
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(prog="iw.py recipe gemma-26b-q4" if argv is not None else None,description=__doc__)
    p.add_argument("--dir",type=Path,default=ROOT/"models/gemma26-q4-install")
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--cpu-moe-layers",type=int,default=0,help="Force the first N layers' experts onto CPU when using CUDA")
    p.add_argument("--stage-gib",type=float,help="Download/resume only this total amount of the GGUF, then stop. Not runnable until complete.")
    p.add_argument("--offline",action="store_true",help="Do not connect to the internet; require already-installed weights and runtime.")
    p.add_argument("--plan",action="store_true",help="Print sizes and target directory without writing files or using the network.")
    a=p.parse_args(argv)
    if not 1<=a.threads<=128 or not 0<=a.cpu_moe_layers<=48:
        p.error("invalid thread or CPU expert layer count")
    if a.cpu_moe_layers and a.device=="cpu":
        p.error("--cpu-moe-layers requires CUDA")
    if a.stage_gib is not None and (not 0<a.stage_gib<MODEL.size/GIB or a.offline):
        p.error("--stage-gib must be a positive partial size and cannot be used offline")
    d=a.dir.expanduser().resolve()
    if a.plan:
        log(f"Model: {MODEL.name}, {MODEL.size/1e9:.2f} GB.")
        log(f"Directory: {d}. Linux x86-64, Python 3.12+, existing GPU driver for CUDA.")
        log("Complete model on SSD required for inference. RAM and optional VRAM serve local weights; no web fallback during generation.")
        if a.stage_gib is not None:
            log(f"Staging up to {a.stage_gib:g} GiB of a resumable partial file; no inference.")
        return 0
    if platform.system()!="Linux" or platform.machine() not in ("x86_64","AMD64") or sys.version_info<(3,12):
        p.error("automatic installation supports Linux x86-64 with Python 3.12 or newer")
    d.mkdir(parents=True,exist_ok=True)
    with (d/".install.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage_gib is not None:
            download(MODEL,d,target=int(a.stage_gib*GIB))
            log("Partial staging complete. Run again without --stage-gib to finish and generate.")
            return 0
        reserved=d/(MODEL.name+".partial")
        existing=d/MODEL.name
        remain=0 if existing.is_file() else max(0,MODEL.size-(reserved.stat().st_size if reserved.is_file() else 0))
        if remain and shutil.disk_usage(d).free<remain+128*1024**2:
            raise ValueError(f"Need at least {remain/GIB:.2f} GiB more model space in {d}. No download started.")
        wants_cuda=a.device=="cuda" or a.device=="auto" and nvidia()
        if wants_cuda:
            try:
                if not a.offline and not (d/"runtimes/cuda12/.release-sha256").is_file():
                    if shutil.disk_usage(d).free < remain+3*GIB:
                        raise ValueError("Not enough free disk for the CUDA release and runtime libraries.")
                binary,env=runtime((CUDA,CUDART),d,a.offline)
                shown=subprocess.run([str(binary),"--list-devices"],env=env,capture_output=True,text=True,timeout=20)
                if shown.returncode or not re.search(r"(?m)^\s*CUDA\d+:?",shown.stdout+shown.stderr):
                    raise ValueError("llama.cpp did not report a CUDA device. Check the NVIDIA driver.")
                device="cuda"
            except (ValueError,OSError,subprocess.SubprocessError) as e:
                if a.device=="cuda" or a.cpu_moe_layers:
                    raise
                log(f"CUDA unavailable for this run ({e}); selecting CPU before inference.")
                binary,env=runtime((CPU,),d,a.offline)
                device="cpu"
        else:
            if a.cpu_moe_layers:
                raise ValueError("CPU expert placement requires a detected CUDA device.")
            binary,env=runtime((CPU,),d,a.offline)
            device="cpu"
        weights=download(MODEL,d,offline=a.offline)
        return first_token(binary,env,weights,device,a.threads,a.cpu_moe_layers)


def run(argv=None):
    try:
        return main(argv)
    except (OSError,HTTPException,ValueError,tarfile.TarError,subprocess.SubprocessError) as e:
        log(f"gemma26-q4: {e}")
        return 2


if __name__=="__main__":
    sys.exit(run())
