"""Named entry points for the repository's existing Linux recipes."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

from iw import Config, ROOT, command, engine_python, tool

RECIPES = {
    "local-gguf": "Open an existing GGUF from SSD; never fetch web weights.",
    "ram-gguf": "Load a local GGUF into RAM; never fetch web weights.",
    "qwen4-ple-web": "Local Qwen4 main GGUF; fetch its PLE table from the web.",
    "gemma-e2b-web-chat": "Download once into RAM, then chat on 127.0.0.1.",
    "gemma-e4b-q4-web": "Stage the pinned Gemma GGUF in RAM and generate.",
    "gemma-e4b-bf16-disk": "Run a complete local BF16 checkpoint offline.",
    "gemma-e4b-bf16-web": "Fetch BF16 weights on demand; CPU by default.",
    "gemma-e4b-bf16-hybrid": "Prepare a partial disk cache once; check RAM/disk before HTTP.",
    "gemma-26b-q4": "Install pinned Gemma 26B Q4_0 and generate locally.",
    "gemma-26b-q4-hybrid": "Experimental CPU pager: local cache plus exact HTTP expert misses.",
    "gemma-26b-web-server": "Experimental BF16 CPU server; web misses are slow.",
    "qwen4-35b-web": "Qwen4 IQ2_S CPU replay; web-streamed experts, slow.",
    "qwen38-177b-web": "Qwen3.8 FN IQ3_S CPU replay; slow proof of concept.",
}
SERVER = {"gemma-e2b-web-chat","gemma-26b-web-server"}
SPARSE = {"qwen4-35b-web","qwen38-177b-web"}
HYBRID = "gemma-e4b-bf16-hybrid"


def backend_path(raw, name):
    if name == "llama-completion":
        return tool(raw or name)
    binpath = shutil.which(raw or name)
    if not binpath:
        raise ValueError(f"{name} not found. Pass --backend /path/to/{name} (see GUIDE.md).")
    return str(Path(binpath).absolute())


def recipe(a):
    name = a.name
    if a.prepare and name != HYBRID:
        raise ValueError("--prepare is only for gemma-e4b-bf16-hybrid.")
    if name in SERVER | SPARSE and a.compute != "cpu":
        raise ValueError("This recipe is documented and checked for CPU only.")
    root = ROOT
    hook_build = None
    wd = root
    if name in SERVER:
        if a.prompt is not None or a.tokens is not None:
            raise ValueError("Server recipes take prompts and token limits in their HTTP requests.")
        if name == "gemma-e2b-web-chat":
            binpath = backend_path(a.backend,"llama-server")
            cmd = [sys.executable,str(root/"serve_web_chat.py"),"--backend",binpath,"--port",str(a.port)]
        else:
            cmd = [engine_python(),str(root/"serve_moe.py"),"--port",str(a.port)]
        if a.threads:
            cmd += ["--threads",str(a.threads)]
        return wd, hook_build, cmd
    if name in SPARSE:
        if not a.backend:
            raise ValueError("Pass --backend with the pinned llama-completion from this recipe's README.")
        binpath = backend_path(a.backend,"llama-completion")
        q4 = name=="qwen4-35b-web"
        base = root/"experiments"/("qwen4-web" if q4 else "qwen3.8-flash-next")
        wd = base
        run_id = time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]
        scratch = base/".tmp"/f"recipe-{run_id}"
        hook = scratch/"pager.so"
        inc = base/"llama.cpp/ggml/include" if q4 else base/"headers"
        source = base/("qwen_expert_pager.c" if q4 else "flash177/qwen_expert_pager.c")
        if q4 and a.include:
            inc = Path(a.include).expanduser().resolve()
        if not inc.is_dir():
            raise ValueError("Missing ggml headers. Qwen4 accepts --include /path/to/llama.cpp/ggml/include.")
        hook_build = ["cc","-O2","-Wall","-shared","-fPIC",f"-I{inc}",str(source),"-ldl","-o",str(hook)]
        cmd = [sys.executable,str(base/("run_qwen_cli.py" if q4 else "flash177/run_flash.py")),
               "--backend",binpath,"--hook",str(hook),"--output",str(scratch/"result")]
        cmd += (["--workers","20","--range-gap-kib","768","--prompt",a.prompt or "The capital of France is",
                 "--tokens",str(a.tokens or 4)] if q4 else
                ["--workers","24","--cache-mb","180","--chunk-mib","8","--prompt",a.prompt or "1+1=",
                 "--tokens",str(a.tokens or 1)])
        return wd, hook_build, cmd

    mapping = {
        "local-gguf": ("qwen","disk"), "ram-gguf": ("qwen","ram"),
        "qwen4-ple-web": ("qwen","web"), "gemma-e4b-q4-web": ("gemma-q4","web"),
        "gemma-e4b-bf16-disk": ("gemma","disk"), "gemma-e4b-bf16-web": ("gemma","web"),
        HYBRID: ("gemma","hybrid"),
    }
    model, source = mapping[name]
    path = a.path or (str(root/".weights-cache") if name == HYBRID else "")
    if not path and (source in ("disk","ram") or name == "qwen4-ple-web"):
        raise ValueError("Pass --path to the local checkpoint (or first GGUF shard).")
    prompt = a.prompt or ("What is two plus two?" if model=="gemma" else "Continue the list: one, two, three,")
    cfg = Config(model=model,source=source,path=path,compute=a.compute,prompt=prompt,
                 tokens=str(a.tokens or (1 if model=="gemma" else 16)),threads=str(a.threads or ""),
                 llama=a.backend or "llama-completion",ram_mib=str(a.ram_mib),
                 gpu_layers=a.gpu_layers,cpu_moe=str(a.cpu_moe),context=str(a.context))
    if name == HYBRID and not a.prepare and not (Path(path).expanduser()/"manifest.json").is_file():
        raise ValueError("Prepare this disk cache first: python3 iw.py recipe gemma-e4b-bf16-hybrid --prepare (use the same --path).")
    cmd = command(cfg,action="warm" if a.prepare else "generate")
    if a.prepare:
        cmd += ["--cache-mib",str(a.cache_mib)]
    return wd, hook_build, cmd


def run(args):
    if args and args[0] == "gemma-26b-q4-hybrid":
        entry = ROOT / "experiments" / "gemma26-hybrid" / "run.py"
        return subprocess.call([sys.executable, str(entry), *args[1:]], cwd=ROOT)
    if args and args[0] == "gemma-26b-q4":
        from install_gemma26 import run as install
        return install(args[1:])
    p=argparse.ArgumentParser(prog="iw.py recipe",description="Run one existing Internet Weight recipe. The explicit Gemma 26B Q4 installers can set up their runtime.")
    p.add_argument("name",nargs="?",choices=RECIPES)
    p.add_argument("--path",help="Local model or hybrid cache path")
    p.add_argument("--backend",help="Path to the compatible llama-completion or llama-server")
    p.add_argument("--include",help="ggml headers directory for Qwen4 sparse hook")
    p.add_argument("--compute",choices=("cpu","gpu"),default="cpu")
    p.add_argument("--gpu-layers",default="auto")
    p.add_argument("--cpu-moe",type=int,default=0)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--prompt")
    p.add_argument("--tokens",type=int)
    p.add_argument("--threads",type=int)
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--prepare",action="store_true",help="Fill the bounded Gemma hybrid disk cache")
    p.add_argument("--cache-mib",type=int,default=4430)
    p.add_argument("--ram-mib",type=int,default=128)
    p.add_argument("--plan",action="store_true",help="Print the command without loading weights or connecting to an origin")
    a=p.parse_args(args)
    if not a.name:
        for name, desc in RECIPES.items():
            print(f"{name:25} {desc}")
        return 0
    if not (1<=a.port<=65535 and 0<=a.ram_mib and 0<a.cache_mib and
            0<a.context and 0<=a.cpu_moe and
            (a.tokens is None or a.tokens>0) and (a.threads is None or a.threads>0)):
        p.error("port and sizes must be within their valid ranges")
    try:
        wd, hook, cmd=recipe(a)
        if a.plan:
            if hook:
                print(shlex.join(hook))
            print(shlex.join(cmd))
            return 0
        if hook:
            work=Path(hook[-1]).parent
            work.mkdir(parents=True,exist_ok=False)
            subprocess.run(hook,cwd=wd,check=True)
        return subprocess.call(cmd,cwd=wd)
    except (OSError,ValueError,ImportError,subprocess.SubprocessError) as e:
        print(f"internet-weight: {e}",file=sys.stderr)
        return 2
