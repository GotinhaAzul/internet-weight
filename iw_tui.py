"""Curses console for internet-weight. No GUI or TUI package required on Unix."""
from collections import deque
import curses
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import threading
import time

from iw import command

LABEL = {
    "model": "Modelo", "source": "Fonte dos pesos", "compute": "Cálculo",
    "path": "Arquivo / pasta", "origin": "Origem HTTP (opcional)", "prompt": "Prompt",
    "tokens": "Tokens", "threads": "Threads (auto se vazio)", "ram_mib": "Cache RAM (MiB)",
    "attention": "Atenção", "llama": "Binário llama-completion", "table": "Tabela PLE local",
    "context": "Contexto", "backbone": "GGUF principal", "gpu_layers": "Camadas GPU", "cpu_moe": "Camadas MoE na CPU",
    "expert_cache": "Cache MoE GPU (MiB)",
}
DISPLAY = {"gemma": "Gemma 4 E4B BF16", "gemma-q4": "Gemma 4 E4B Q4", "qwen": "Qwen4 / GGUF", "web": "Web", "disk": "Disco",
           "hybrid": "Disco + Web", "mmap": "Disco (mmap)", "ram": "RAM", "cpu": "CPU", "gpu": "GPU"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\a]*(?:\a|\x1b\\)")


def safe(text):
    return "".join(c for c in ANSI.sub("", text) if c == "\n" or c.isprintable())


def fields(cfg):
    names = ["model", "source", "compute", "prompt", "tokens", "threads"]
    if cfg.model == "gemma":
        names += ["ram_mib", "attention"]
        if cfg.source in ("disk", "hybrid"):
            names += ["path"]
        if cfg.source != "disk":
            names += ["origin"]
    elif cfg.model == "gemma-q4":
        names += ["llama", "context", "origin" if cfg.source == "web" else "path"]
        if cfg.compute == "gpu":
            names += ["gpu_layers"]
    else:
        names += ["path", "llama", "context"]
        names += ["origin", "backbone"] if cfg.source == "web" else ["table"]
        if cfg.compute == "gpu":
            names += ["gpu_layers", "cpu_moe", "expert_cache"]
    return names


def choices(cfg, key):
    if key == "source":
        return ("web", "disk", "hybrid") if cfg.model == "gemma" else ("web", "disk", "ram")
    return {"model": ("gemma", "gemma-q4", "qwen"), "compute": ("cpu", "gpu"),
            "attention": ("eager", "sdpa"), "backbone": ("mmap", "ram")}.get(key)


def lines(text, width):
    for line in text.split("\n"):
        if not line:
            yield ""
        else:
            for i in range(0, len(line), width):
                yield line[i:i + width]


class Run:
    def __init__(self, cmd):
        self.events = Queue(maxsize=1024)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     stdin=subprocess.DEVNULL, bufsize=0,
                                     env={**os.environ, "IW_TELEMETRY": "1"})
        self.started = time.monotonic()
        self.cancelled = None
        self.done = 0
        self.proc_check = 0
        self.samples = deque(maxlen=24)
        self.threads = [
            threading.Thread(target=self.read, args=(pipe, kind), daemon=True)
            for pipe, kind in ((self.proc.stdout, "out"), (self.proc.stderr, "log"))
        ]
        for thread in self.threads:
            thread.start()

    def read(self, pipe, kind):
        import codecs
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            with pipe:
                for chunk in iter(lambda: pipe.read(8192), b""):
                    self.events.put((kind, decoder.decode(chunk)))
                tail = decoder.decode(b"", final=True)
                if tail:
                    self.events.put((kind, tail))
        finally:
            self.events.put(("done", None))

    def stop(self):
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
            self.cancelled = time.monotonic()

    def drain(self, logs, output, metrics, pending):
        for _ in range(128):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "out":
                output.append(value)
            elif kind == "done":
                self.done += 1
            else:
                rows = (pending + value).split("\n")
                pending = rows.pop()[-8192:]
                for row in rows:
                    if row.startswith("{"):
                        try:
                            stats = json.loads(row)
                        except ValueError:
                            pass
                        else:
                            if isinstance(stats, dict) and ("iw_event" in stats or "ttft_s" in stats or "cached_bytes" in stats):
                                metrics.update({k: v for k, v in stats.items() if k != "iw_event" or v != "gpu"})
                                if stats.get("iw_event") == "token" and stats.get("live_tokens_s"):
                                    self.samples.append(stats["live_tokens_s"])
                                continue
                    if row.strip():
                        logs.append(row)
        if time.monotonic() - self.proc_check >= .5 and self.proc.poll() is None:
            self.proc_check = time.monotonic()
            try:
                proc = Path("/proc") / str(self.proc.pid)
                for line in (proc / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        metrics["rss_bytes"] = int(line.split()[1]) * 1024
                        break
                for line in (proc / "io").read_text().splitlines():
                    if line.startswith("read_bytes:"):
                        metrics["physical_reads"] = int(line.split()[1])
                        break
            except (OSError, ValueError):
                pass
        if self.done == 2 and pending:
            logs.append(pending)
            pending = ""
        if self.cancelled and time.monotonic() - self.cancelled > 2 and self.proc.poll() is None:
            self.proc.kill()
        return pending


def ui(screen, cfg):
    curses.raw()
    screen.keypad(True)
    screen.timeout(100)
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    at = 0
    active = None
    edit = None
    logs = deque(maxlen=100)
    output = deque(maxlen=128)
    metrics = {}
    pending = ""
    state = "Pronto"
    log_only = False
    scroll = 0
    samples = ()
    while True:
        if active:
            pending = active.drain(logs, output, metrics, pending)
            samples = tuple(active.samples)
            rc = active.proc.poll()
            if rc is not None and active.done == 2 and active.events.empty():
                state = ("Cancelado" if active.cancelled else "Concluído" if rc == 0
                         else f"Falhou (código {rc}). Veja o log.")
                active = None
        h, w = screen.getmaxyx()
        screen.erase()

        def draw(y, x, text, width=None, attr=0):
            if not 0 <= y < h or not 0 <= x < w - 1:
                return
            limit = min(width or w, w - x - 1)
            if limit > 0:
                try:
                    screen.addnstr(y, x, safe(text).replace("\n", " "), limit, attr)
                except curses.error:
                    pass

        if h < 17 or w < 55:
            draw(0, 0, "internet-weight: aumente o terminal (mínimo 55 × 17).")
            draw(1, 0, "Q sai; Esc cancela a execução.")
        else:
            wide = w >= 100
            split = min(47, w // 2) if wide else w - 1
            menu_height = h - 5 if wide else min(8, max(4, (h - 5) // 2))
            draw(0, 1, " internet-weight ", attr=curses.A_REVERSE | curses.A_BOLD)
            draw(0, 20, "Inferência local • pesos onde você escolher", attr=curses.A_BOLD)
            draw(2, 1, "CONFIGURAÇÃO", attr=curses.A_BOLD)
            keys = fields(cfg)
            at = min(at, len(keys) - 1)
            start = max(0, at - menu_height + 1)
            for y, name in enumerate(keys[start:start + menu_height], 3):
                value = getattr(cfg, name)
                value = DISPLAY.get(value, value) or "(vazio / padrão)"
                if name == "source" and cfg.model == "gemma-q4" and cfg.source == "web":
                    value = "Web → RAM (GGUF completo)"
                draw(y, 1, f"{LABEL[name]:<23} {value}", split - 2,
                     curses.A_REVERSE if name == keys[at] else 0)
            x = split + 1 if wide else 1
            y = 2 if wide else 4 + menu_height
            available = h - 2 - y
            if available > 1:
                width = max(8, w - x - 2)
                stage = {"load": "Carregando", "prefill": "Processando prompt",
                         "token": "Gerando", "ple": "Lendo a tabela", "ple_cache": "Tabela em cache",
                         "download": "Web → RAM", "download_ready": "GGUF pronto na RAM"}
                mib = 1024**2
                fmt = lambda key: f"{metrics[key] / mib:.1f} MiB" if key in metrics else "—"
                ttft = f"{metrics['ttft_s'] + metrics.get('q4_fetch_s', 0):.2f}s" if "ttft_s" in metrics else "—"
                rate = f"{metrics.get('live_tokens_s', 0):.2f} tok/s" if metrics.get("generated_tokens", 0) > 1 else "—"
                bars = "▁▂▃▄▅▆▇█"
                trace = "".join(bars[min(7, int(7 * rate / max(samples)))] for rate in samples) if samples else ""
                vram = (f"VRAM global: {fmt('gpu_used_bytes')} / {fmt('gpu_total_bytes')}"
                        if "gpu_total_bytes" in metrics else f"VRAM pico: {fmt('peak_vram_bytes')}")
                display_stats = [
                    f"{stage.get(metrics.get('iw_event'), 'Aguardando')} • {metrics.get('generated_tokens', 0)} tokens • {rate} {trace}",
                    f"Primeiro token: {ttft}   ID: {metrics.get('token_id', '—')}",
                    f"Web: {fmt('checkpoint_bytes')} / {metrics.get('range_requests', '—')} pedidos   Cache: {metrics.get('ram_hits', '—')} hits",
                    f"RAM do processo: {fmt('rss_bytes')}   {vram}",
                    f"Leitura física (Linux): {fmt('physical_reads')}  Pesos locais: {fmt('local_checkpoint_bytes')}",
                ]
                if "download_total_bytes" in metrics and "q4_fetch_s" not in metrics:
                    percent = 100 * metrics.get("checkpoint_bytes", 0) / metrics["download_total_bytes"]
                    display_stats[1] = f"Pesos na RAM: {percent:.1f}%  |  {metrics.get('download_mib_s', 0):.1f} MiB/s"
                if "web_batch_ms" in metrics:
                    display_stats.append(f"Último lote de rede: {metrics['web_batch_ms']:.1f} ms")
                if "cached_bytes" in metrics:
                    display_stats.append(f"Pesos preparados: {fmt('cached_bytes')}")
                compact = available < 9
                n_stats = min(len(display_stats), 2 if compact else max(2, available - 5))
                for i, row in enumerate(display_stats[:n_stats], y):
                    draw(i, x, row, width, curses.A_BOLD if i == y else 0)
                y += n_stats
                avail = h - 2 - y
                if avail > 1:
                    draw(y, x, "LOG • PgUp/PgDn" if log_only else "SAÍDA • PgUp/PgDn", attr=curses.A_BOLD)
                    body = safe("".join(output)) if not log_only else ""
                    if log_only or not body:
                        rendered = [line for msg in logs for line in lines(safe(msg), width)]
                    else:
                        rendered = list(lines(body, width))
                    visible = avail - 1
                    scroll = min(scroll, max(0, len(rendered) - visible))
                    end = len(rendered) - scroll
                    for i, row in enumerate(rendered[max(0, end - visible):end], y + 1):
                        draw(i, x, row, width)

            status = state
            if active:
                status = f"Executando • {time.monotonic() - active.started:.1f} s"
            draw(h - 2, 1, status, attr=curses.A_BOLD)
            draw(h - 1, 1, "↑↓ mover · Enter editar · R rodar · L log/saída · Esc cancelar · Q sair · W preparar cache")
            if edit:
                name, content = edit
                draw(h - 2, 1, f"{LABEL[name]}: {content[-(w-28):]}_", attr=curses.A_REVERSE)
                draw(h - 1, 1, "Digite ou cole. Enter confirma; Esc volta.")
        screen.refresh()
        try:
            key = screen.get_wch()
        except curses.error:
            continue
        if edit:
            name, content = edit
            if key in ("\n", "\r", curses.KEY_ENTER):
                setattr(cfg, name, content)
                edit = None
            elif key == "\x1b":
                edit = None
            elif key in (curses.KEY_BACKSPACE, "\b", "\x7f"):
                edit = (name, content[:-1])
            elif key == "\x15":
                edit = (name, "")
            elif isinstance(key, str) and key.isprintable() and len(content) < 16000:
                edit = (name, content + key)
            continue
        keys = fields(cfg)
        if key in ("q", "Q", "\x03"):
            if active:
                active.stop()
                try:
                    active.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    active.proc.kill()
                    active.proc.wait()
            return
        if key == "\x1b" and active:
            active.stop()
        elif key in ("l", "L"):
            log_only = not log_only
            scroll = 0
        elif key == curses.KEY_PPAGE:
            scroll += 5
        elif key == curses.KEY_NPAGE:
            scroll = max(0, scroll - 5)
        elif key in (curses.KEY_UP, "k"):
            at = (at - 1) % len(keys)
        elif key in (curses.KEY_DOWN, "j", "\t"):
            at = (at + 1) % len(keys)
        elif key in ("\n", "\r", " ", curses.KEY_ENTER, curses.KEY_LEFT, curses.KEY_RIGHT) and not active:
            name = keys[at]
            options = choices(cfg, name)
            if options:
                old = getattr(cfg, name)
                step = -1 if key == curses.KEY_LEFT else 1
                setattr(cfg, name, options[(options.index(old) + step) % len(options)] if old in options else options[0])
                if name == "model":
                    cfg.source = "web" if cfg.model == "gemma" else "disk"
                    cfg.origin = ""
                    cfg.path = ""
                if name == "source":
                    cfg.path = "" if cfg.model == "gemma" else cfg.path
            elif key not in (curses.KEY_LEFT, curses.KEY_RIGHT):
                edit = (name, getattr(cfg, name))
        elif key in ("r", "R", "w", "W", curses.KEY_F5) and not active:
            logs.clear()
            output.clear()
            metrics.clear()
            pending = ""
            scroll = 0
            samples = ()
            log_only = False
            try:
                action = "warm" if key in ("w", "W") else "generate"
                active = Run(command(cfg, action=action))
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                state = "Não foi possível iniciar."
                logs.append(str(exc))
                log_only = True


def tui(cfg):
    if not (os.isatty(0) and os.isatty(1)):
        raise ValueError("A TUI precisa de um terminal interativo. Use 'iw.py run' em scripts.")
    try:
        curses.wrapper(ui, cfg)
    except curses.error as exc:
        raise ValueError(f"Não consegui abrir o terminal: {exc}") from exc
