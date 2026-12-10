#!/usr/bin/env python3
"""Terminal launcher for the two tested internet-weight backends."""
import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
QWEN_TABLE = (
    "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/"
    "resolve/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce/"
    "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
)
WEB_TUNING = [
    "--http-workers", "8", "--decoder-page-mib", "192",
    "--head-page-rows", "16384", "--overlap-startup",
]
WEB_GENERATE = [
    "--prefetch-next-layer", "--prefetch-depth", "6", "--prefetch-mib", "1152",
    "--embedding-mode", "merged", "--prefetch-auxiliary",
]


@dataclass
class Config:
    model: str = "qwen"
    source: str = "disk"
    compute: str = "cpu"
    path: str = ""
    origin: str = ""
    prompt: str = "Quanto é dois mais dois?"
    tokens: str = "16"
    threads: str = ""
    ram_mib: str = "0"
    attention: str = "eager"
    llama: str = "llama-completion"
    table: str = ""
    backbone: str = "mmap"
    context: str = "2048"
    gpu_layers: str = "auto"
    cpu_moe: str = "0"
    expert_cache: str = "0"
    run_dir: str = ""
    range_gap_kib: str = "0"


def positive(value, label, zero=False):
    try:
        n = int(value)
    except (ValueError, TypeError):
        raise ValueError(f"{label}: use um número inteiro") from None
    if n < (0 if zero else 1):
        raise ValueError(f"{label}: valor fora do intervalo")
    return str(n)


def existing(raw, label, directory=False):
    if not raw.strip():
        raise ValueError(f"Informe {label}")
    p = Path(raw).expanduser().resolve()
    if not (p.is_dir() if directory else p.is_file()):
        raise ValueError(f"{label} não encontrado: {p}")
    return str(p)


def tool(raw):
    if not raw:
        raise ValueError("Informe o binário llama-completion")
    bundled = ROOT / ".llama.cpp" / "build" / "bin" / "llama-completion"
    binary = (str(bundled) if raw == "llama-completion" and os.access(bundled, os.X_OK)
              else shutil.which(os.path.expanduser(raw)))
    if binary is None:
        raise ValueError("llama-completion não encontrado. Veja qwen4-ple-web/README.md.")
    return str(Path(binary).absolute())


def devices(binary):
    probe = subprocess.run([binary, "--list-devices"], capture_output=True, text=True,
                           errors="replace", timeout=10)
    lines = (probe.stdout + "\n" + probe.stderr).splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "Available devices:":
            found = []
            for line in lines[i + 1:]:
                if not line.startswith((" ", "\t")):
                    break
                line = line.strip()
                if line and line != "(none)":
                    found.append(line)
            if probe.returncode == 0 and found:
                return found
    raise ValueError("Esse llama-completion não reportou uma GPU. Use CPU ou compile o backend de GPU.")


ENGINE_MODULES = ("torch", "transformers", "safetensors")


def engine_python():
    """Interpreter that can import the Gemma engine's dependencies."""
    def ready(executable):
        try:
            if os.path.abspath(executable) == os.path.abspath(sys.executable):
                return all(importlib.util.find_spec(name) for name in ENGINE_MODULES)
            check = ("import importlib.util as u, sys; "
                     f"sys.exit(0 if all(u.find_spec(n) for n in {ENGINE_MODULES!r}) else 1)")
            return subprocess.run([executable, "-c", check], capture_output=True,
                                  timeout=15).returncode == 0
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

    for executable in (sys.executable, str(ROOT / ".venv" / "bin" / "python")):
        if ready(executable):
            return executable
    raise ValueError("O backend Gemma precisa de torch e transformers. Ative o .venv "
                     "descrito em EXPERIMENTO.md ou instale requirements.txt no Python atual.")


def command(cfg, *, action="generate"):
    """Common command path for the CLI, TUI and A/B benchmarks; never uses a shell."""
    compute = cfg.compute
    if compute not in ("cpu", "gpu"):
        raise ValueError("Cálculo inválido")
    if action == "generate" and not cfg.prompt.strip():
        raise ValueError("Escreva um prompt")
    tokens = positive(cfg.tokens, "Tokens")
    threads = positive(cfg.threads, "Threads") if cfg.threads.strip() else None
    origin = cfg.origin.strip()
    if origin and not re.match(r"https?://", origin):
        raise ValueError("A origem deve começar com http:// ou https://")
    if cfg.model == "qwen-sparse":
        if action!="generate" or cfg.source!="web" or cfg.compute!="cpu":
            raise ValueError("Qwen paginado requer Web e CPU")
        if not cfg.run_dir:
            raise ValueError("Informe a pasta de saída com --run-dir")
        hook=ROOT / "qwen_expert_pager.so"
        return [sys.executable,"-u",str(ROOT/"run_qwen_cli.py"),"--tui-feed",
                "--backend",tool(cfg.llama),"--hook",existing(str(hook),"paginador"),
                "--output",cfg.run_dir,"--workers",str(threads or 20),"--range-gap-kib",cfg.range_gap_kib,
                "--tokens",str(tokens),"--prompt",cfg.prompt]
    if cfg.model == "gemma":
        if cfg.source not in ("web", "hybrid", "disk"):
            raise ValueError("Fonte de pesos inválida para Gemma")
        if cfg.attention not in ("eager", "sdpa"):
            raise ValueError("Atenção inválida")
        cmd = [engine_python(), "-u", str(ROOT / "engine.py"), action, "--progress"]
        if cfg.source == "disk":
            checkpoint = existing(cfg.path, "a pasta do checkpoint", directory=True)
            existing(str(Path(checkpoint) / "model.safetensors"), "model.safetensors")
            cmd += ["--checkpoint", checkpoint, "--http-workers", "2",
                    "--decoder-page-mib", "192", "--head-page-rows", "16384", "--embedding-mode", "merged"]
        else:
            cmd += WEB_TUNING
            if origin:
                cmd += ["--base-url", origin]
            if cfg.source == "hybrid":
                if action == "warm":
                    if not cfg.path.strip():
                        raise ValueError("Informe o caminho do cache híbrido")
                    cache = str(Path(cfg.path).expanduser().absolute())
                else:
                    cache = existing(cfg.path, "a pasta do cache híbrido", directory=True)
                cmd += ["--cache-dir", cache]
        if action == "warm":
            if cfg.source != "hybrid":
                raise ValueError("Preparar cache só está disponível no Gemma híbrido")
            return cmd
        cmd += ["--prompt", cfg.prompt, "--max-new-tokens", tokens,
                "--device", "cuda" if compute == "gpu" else "cpu",
                "--ram-cache-mib", positive(cfg.ram_mib, "Cache RAM", zero=True),
                "--attention", cfg.attention, "--stream"]
        if threads:
            cmd += ["--threads", threads]
        if cfg.source != "disk":
            cmd += WEB_GENERATE
        return cmd
    if cfg.model not in ("qwen", "gemma-q4") or action != "generate" or cfg.source not in ("web", "disk", "ram"):
        raise ValueError("Configuração do modelo GGUF inválida")
    binary = tool(cfg.llama)
    q4_web = cfg.model == "gemma-q4" and cfg.source == "web"
    model = None if q4_web else existing(cfg.path, "o GGUF principal")
    cmd = [binary, "-p", cfg.prompt, "-n", tokens, "-c", positive(cfg.context, "Contexto"),
           "-no-cnv", "--no-warmup", "--no-display-prompt", "--simple-io", "--temp", "0"]
    if threads:
        cmd += ["-t", threads]
    if q4_web:
        cmd += ["--load-mode", "mmap", "--lazy-mode", "on"]
    elif cfg.source == "web":
        if cfg.backbone not in ("mmap", "ram"):
            raise ValueError("GGUF principal: escolha mmap ou ram")
        cmd += ["--ple", origin or QWEN_TABLE, "--load-mode", "none" if cfg.backbone == "ram" else "mmap"]
    elif cfg.source == "ram":
        cmd += ["--load-mode", "none", "--lazy-mode", "off"]
    else:
        cmd += ["--load-mode", "mmap", "--lazy-mode", "on"]
    if cfg.model == "qwen" and cfg.source != "web" and cfg.table.strip():
        cmd += ["--ple", existing(cfg.table, "a tabela PLE")]
    if compute == "cpu":
        cmd += ["-ngl", "0"]
    else:
        devices(binary)
        gpu = cfg.gpu_layers if cfg.gpu_layers in ("auto", "all") else positive(cfg.gpu_layers, "Camadas GPU")
        cmd += ["-ngl", gpu]
        if cfg.model == "qwen":
            cpu_moe = positive(cfg.cpu_moe, "Camadas MoE CPU", zero=True)
            expert_cache = positive(cfg.expert_cache, "Cache de especialistas", zero=True)
            if int(cpu_moe):
                cmd += ["--n-cpu-moe", cpu_moe]
            if int(expert_cache):
                cmd += ["--moe-cache-mib", expert_cache]
    if q4_web:
        wrapper = [sys.executable, "-u", str(ROOT / "web_gguf.py")]
        if origin:
            wrapper += ["--url", origin]
        return [*wrapper, "--", *cmd]
    return [cmd[0], "-m", model, *cmd[1:]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", nargs="?", choices=("tui", "run", "warm"), default="tui")
    for key, value in vars(Config()).items():
        cli.add_argument("--" + key.replace("_", "-"), default=value)
    cli.add_argument("--cache-mib", type=float, default=4430, help="Teto do cache persistente, só no warm")
    args = cli.parse_args()
    cfg = Config(**{key: getattr(args, key) for key in vars(Config())})
    try:
        if args.action == "tui":
            from iw_tui import tui
            tui(cfg)
            return 0
        cmd = command(cfg, action="warm" if args.action == "warm" else "generate")
        if args.action == "warm":
            cmd += ["--cache-mib", str(args.cache_mib)]
        return subprocess.call(cmd)
    except (OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        print(f"internet-weight: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

