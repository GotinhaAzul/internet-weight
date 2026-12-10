"""Curses console for internet-weight. No GUI or TUI package required on Unix."""
from collections import deque
import curses
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import subprocess
import threading
import time

from iw import command
from iw_dashboard import Dashboard, PHASES, MIB, bar, duration, spark, units

LABEL = {
    "model": "Modelo", "source": "Fonte dos pesos", "compute": "Cálculo",
    "path": "Arquivo / pasta", "origin": "Origem HTTP (opcional)", "prompt": "Prompt",
    "tokens": "Tokens", "threads": "Threads (auto se vazio)", "ram_mib": "Cache RAM (MiB)",
    "attention": "Atenção", "llama": "Binário llama-completion", "table": "Tabela PLE local",
    "context": "Contexto", "backbone": "GGUF principal", "gpu_layers": "Camadas GPU", "cpu_moe": "Camadas MoE na CPU",
    "expert_cache": "Cache MoE GPU (MiB)",
}
DISPLAY = {"qwen-sparse": "Qwen4 35B A3B · IQ2_S", "gemma": "Gemma 4 E4B BF16", "gemma-q4": "Gemma 4 E4B Q4", "qwen": "Qwen4 / GGUF", "web": "Web", "disk": "Disco",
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
    elif cfg.model == "qwen-sparse":
        return ["model","source","compute","prompt","tokens"]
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
    return {"model": ("gemma", "gemma-q4", "qwen","qwen-sparse"), "compute": ("cpu", "gpu"),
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
                                     stdin=subprocess.DEVNULL, bufsize=0, start_new_session=True,
                                     env={**os.environ, "IW_TELEMETRY": "1"})
        self.started = time.monotonic()
        self.cancelled = None
        self.done = 0
        self.proc_check = 0
        self.cpu_sample = None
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
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.cancelled = time.monotonic()

    def drain(self, logs, output, dashboard, pending):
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
                                dashboard.apply(stats, time.monotonic())
                                continue
                    if row.strip():
                        logs.append(row)
        now = time.monotonic()
        if now - self.proc_check >= .5 and self.proc.poll() is None:
            self.proc_check = now
            proc = Path("/proc") / str(self.proc.pid)
            native = {}
            try:
                for line in (proc / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        native["rss_bytes"] = int(line.split()[1]) * 1024
                        break
                # /proc shows CPU consumption relative to one core, so >100% is normal.
                stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                used = (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")
                if self.cpu_sample:
                    at, prev = self.cpu_sample
                    native["cpu_pct"] = max(0, 100 * (used - prev) / max(now - at, .001))
                self.cpu_sample = now, used
                for line in (proc / "io").read_text().splitlines():
                    if line.startswith("read_bytes:"):
                        native["physical_reads"] = int(line.split()[1])
                        break
            except (OSError, ValueError, IndexError, KeyError):
                pass
            dashboard.apply(native, now)
        dashboard.sample(now)
        if self.done == 2 and pending:
            logs.append(pending)
            pending = ""
        if self.cancelled and time.monotonic() - self.cancelled > 2 and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)
        return pending


def colors():
    roles = dict(title=curses.A_BOLD, label=curses.A_BOLD, dim=curses.A_DIM,
                 net=curses.A_BOLD, tokens=curses.A_BOLD, warning=curses.A_BOLD)
    if curses.has_colors():
        try:
            curses.start_color()
            bg = curses.COLOR_BLACK
            try:
                curses.use_default_colors()
                bg = -1
            except curses.error:
                pass
            for i, (key, col) in enumerate((("title", curses.COLOR_CYAN), ("label", curses.COLOR_CYAN),
                    ("net", curses.COLOR_BLUE), ("tokens", curses.COLOR_GREEN),
                    ("warning", curses.COLOR_YELLOW)), 1):
                curses.init_pair(i, col, bg)
                roles[key] |= curses.color_pair(i)
        except curses.error:
            pass
    return roles


def display_frame(dash, now, width, height):
    """A foreground phase plus charts whose sources remain independent."""
    m = dash.received
    phase = PHASES["ple_wait"] if dash.ple_at is not None else PHASES[dash.phase]
    detail = dash.detail if dash.ple_at is None else ""
    if not detail and dash.ple_at is None and dash.phase in ("decode", "prefill") and m.get("batch_tokens"):
        detail = f"lote de {m['batch_tokens']} · contexto {m.get('context_tokens', 0)}"
    since = dash.ple_at if dash.ple_at is not None else dash.phase_start
    elapsed = max(0, (dash.ended if dash.ended is not None else now) - dash.started)
    rows = [("label", f"AGORA  {phase}" + (f" · {detail}" if detail else "")),
            ("dim", f"Fase {duration(max(0, min(now, dash.ended or now) - since))}  │  Total {duration(elapsed)}")]
    target = m.get("download_total_bytes")
    downloaded = dash.latest_web or 0
    limit = dash.token_limit
    count = m.get("generated_tokens", 0)
    net_rate = dash.network_rate(now)
    net_speed = f"{net_rate/MIB:.1f} MiB/s" if net_rate is not None else "—"
    rate = m.get("live_tokens_s", 0)
    speed = f"{rate:.1f} tok/s" if count >= 2 and rate > 0 else "— tok/s"
    eta = dash.download_eta(now)
    token_eta = dash.token_eta(now)
    ttft = dash.ttft()
    first = f"{ttft:.2f}s" if ttft is not None else "—"
    bar_width = min(24, max(8, width // 3))
    if dash.phase == "download" and target and dash.ended is None:
        pct = min(100, 100 * downloaded / target)
        rows += [("net", f"{bar(downloaded, target, bar_width)}  {pct:.1f}%  ·  ETA {duration(eta)}"),
                 ("label", f"GGUF {units(downloaded)} / {units(target)}")]
    elif limit:
        rows += [("tokens", f"{bar(count, limit, bar_width)}  {count}/{limit} tokens  ·  {speed}"),
                 ("label", f"Primeiro token: {first}" +
                    (f"  │  ETA até o limite ~{duration(token_eta)}" if token_eta is not None else ""))]
    else:
        rows.append(("label", f"Primeiro token: {first}"))
    web_bytes = units(dash.latest_web)
    net_title = f"Web: {web_bytes}  │  {net_speed}"
    if m.get("web_inflight"):
        net_title += f"  │  {m['web_inflight']} ativas"
    rows.append(("net", net_title))
    if height >= 9:
        n = min(26, max(5, (width - 24) // 2))
        rows.append(("net", f"REDE  {spark(dash.net_trace, n)}    │    GERAÇÃO  {spark(dash.token_trace, n)}"))
    vram = (f"{units(m.get('gpu_used_bytes'))} global" if "gpu_total_bytes" in m
            else units(m.get("peak_vram_bytes")) if m.get("peak_vram_bytes") else "—")
    cpu = f"{m['cpu_pct']:.0f}%" if "cpu_pct" in m else "—"
    rows.append(("dim", f"CPU {cpu}  │  RAM do processo: {units(m.get('rss_bytes', m.get('peak_rss_bytes')))}  │  VRAM {vram}"))
    if height >= 11:
        rows.append(("dim", f"Pedidos {m.get('range_requests', '—')}  │  Cache {m.get('ram_hits', '—')} hits"
                     f"  │  Disco físico {units(m.get('physical_reads'))}"))
        if "web_batch_ms" in m:
            rows.append(("dim", f"Último lote PLE: {m['web_batch_ms']:.1f} ms"))
    if "expert_bytes" in m:
        rows.append(("dim",f"Experts remotos: {units(m['expert_bytes'])}  │  Pico estimado: {units(m.get('peak_rss_bytes'))}"))
    if m.get("cached_bytes") is not None:
        rows.append(("label", f"Cache preparado: {units(m['cached_bytes'])}"))
    if dash.ended is not None:
        rows[0] = ("label", f"ÚLTIMA FASE  {phase}" + (f" · {detail}" if detail else ""))
    return rows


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
    pending = ""
    state = "Pronto"
    log_only = False
    scroll = 0
    theme = colors()
    dashboard = None
    focus = None
    while True:
        if active:
            pending = active.drain(logs, output, dashboard, pending)
            rc = active.proc.poll()
            if rc is not None and active.done == 2 and active.events.empty():
                state = ("Cancelado" if active.cancelled else "Concluído" if rc == 0
                         else f"Falhou (código {rc}). Veja o log.")
                dashboard.finish(time.monotonic())
                if rc and not active.cancelled:
                    log_only = True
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
            wide = w >= 98
            panel_only = focus if focus is not None else (not wide and dashboard is not None)
            split = 35 if wide else w - 1
            menu_height = h - 6 if wide else min(7, max(3, (h - 5) // 2))
            draw(0, 1, " internet-weight ", attr=theme["title"] | curses.A_REVERSE)
            draw(0, 20, f"{DISPLAY.get(cfg.model, cfg.model)}  /  {DISPLAY.get(cfg.source, cfg.source)}  /  {DISPLAY.get(cfg.compute, cfg.compute)}",
                 attr=theme["title"])
            draw(1, 1, "─" * (w-3), attr=theme["dim"])
            if not panel_only:
                draw(2, 1, "CONFIGURAÇÃO", attr=theme["label"])
                keys = fields(cfg)
                at = min(at, len(keys) - 1)
                start = max(0, at - menu_height + 1)
                if wide:
                    for yy in range(2, h - 2):
                        draw(yy, split, "│", attr=theme["dim"])
                for yy, name in enumerate(keys[start:start + menu_height], 3):
                    value = getattr(cfg, name)
                    value = DISPLAY.get(value, value) or "(padrão)"
                    if name == "source" and cfg.model == "gemma-q4" and cfg.source == "web":
                        value = "Web → RAM"
                    attr = curses.A_REVERSE if name == keys[at] else 0
                    label = LABEL[name]
                    draw(yy, 1, f"{label[:15]:<16}{value}", split - 2, attr)
            x = 1 if panel_only or not wide else split + 2
            y = 2 if panel_only or wide else 3 + menu_height + 1
            width = max(8, w - x - 2)
            available = h - 2 - y
            if dashboard is not None and available > 4:
                visible = display_frame(dashboard, time.monotonic(), width, available)
                for role, row in visible[:max(2, available-4)]:
                    draw(y, x, row, width, theme[role])
                    y += 1
            avail = h - 2 - y
            if avail > 1:
                label = "LOG" if log_only else "SAÍDA"
                draw(y, x, f"{label}  " + "─" * max(0, width-len(label)-2), width, theme["label"])
                body = safe("".join(output)) if not log_only else ""
                if log_only:
                    rendered = [line for msg in logs for line in lines(safe(msg), width)]
                elif not body and cfg.model=="qwen-sparse":
                    rendered = ["Aguardando a primeira saída do Qwen…"]
                elif not body:
                    rendered = [line for msg in logs for line in lines(safe(msg), width)]
                else:
                    rendered = list(lines(body, width))
                scroll = min(scroll, max(0, len(rendered) - avail + 1))
                end = len(rendered) - scroll
                for i, row in enumerate(rendered[max(0, end - avail + 1):end], y + 1):
                    draw(i, x, row, width)
            status = f"Executando • {duration(time.monotonic() - active.started)}" if active else state
            draw(h - 2, 1, status, attr=theme["tokens"] if status == "Concluído" else theme["label"])
            draw(h - 1, 1, "R rodar · D painel · L log · ↑↓ mover · Enter editar · Esc cancelar · Q sair · W cache")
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
        elif key in ("d", "D"):
            natural = screen.getmaxyx()[1] < 98 and dashboard is not None
            focus = not (natural if focus is None else focus)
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
                    cfg.source = "web" if cfg.model in ("gemma","qwen-sparse") else "disk"
                    cfg.origin = ""
                    cfg.path = ""
                if name == "source":
                    cfg.path = "" if cfg.model == "gemma" else cfg.path
            elif key not in (curses.KEY_LEFT, curses.KEY_RIGHT):
                edit = (name, getattr(cfg, name))
        elif key in ("r", "R", "w", "W", curses.KEY_F5) and not active:
            logs.clear()
            output.clear()
            pending = ""
            scroll = 0
            focus = None
            dashboard = None
            log_only = False
            try:
                action = "warm" if key in ("w", "W") else "generate"
                active = Run(command(cfg, action=action))
                dashboard = Dashboard(token_limit=int(cfg.tokens) if action == "generate" else 0,
                                      now=active.started)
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

