"""State and display values for live inference telemetry (no curses dependency)."""
from collections import deque
import math

MIB = 1024**2
PHASES = {
    "start": "Iniciando backend", "load": "Carregando modelo",
    "metadata": "Lendo configuração e tokenizer", "tokenize": "Tokenizando prompt",
    "build": "Montando grafo", "prefill": "Processando prompt",
    "embeddings": "Buscando embeddings", "weights": "Preparando pesos",
    "layer": "Executando camada", "aux": "Executando projeção auxiliar",
    "head": "Calculando logits", "logits_wait": "Buscando pesos para logits", "decode": "Gerando tokens",
    "download": "Baixando GGUF para RAM", "download_ready": "GGUF verificado na RAM",
    "warm": "Preparando cache", "ple_wait": "Buscando linhas PLE",
}


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def units(value):
    if number(value) is None:
        return "—"
    if value >= 1024 * MIB:
        return f"{value/(1024*MIB):.2f} GiB"
    return f"{value/MIB:.1f} MiB"


def duration(seconds):
    if number(seconds) is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.0f} s"
    m, s = divmod(round(seconds), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def bar(done, total, width):
    if not total:
        return "·" * width
    n = min(width, max(0, int(width * done / total)))
    return "━" * n + "─" * (width - n)


def spark(samples, width=24):
    values = list(samples)[-width:]
    if not values:
        return "—"
    levels = "▁▂▃▄▅▆▇█"
    peak = max(values) or 1
    return "".join(levels[min(7, round(7 * v / peak))] for v in values)


class Dashboard:
    """Only compute ETAs from a known budget and recently observed progress."""
    def __init__(self, token_limit=0, now=0):
        self.token_limit = token_limit
        self.started = now
        self.ended = None
        self.phase = "start"
        self.phase_start = now
        self.detail = ""
        self.ple_at = None
        self.last_token_at = None
        self.last_byte_at = None
        self.latest_web = None
        self.received = {}
        self.io_series = deque(maxlen=13)
        self.net_trace = deque(maxlen=30)
        self.token_trace = deque(maxlen=30)
        self.token_previous = None
        self.last_plot = None

    def phase_to(self, phase, now, detail=""):
        if (phase, detail) != (self.phase, self.detail):
            self.phase, self.detail, self.phase_start = phase, detail, now

    def apply(self, stats, now):
        event = stats.get("iw_event")
        # Snapshot fields are independent of phase: a background transfer or a GPU
        # sample must not hide the actual foreground operation.
        for key, value in stats.items():
            n = number(value)
            if key not in ("iw_event", "phase", "detail") and n is not None:
                self.received[key] = n
        counter = number(stats.get("web_received_bytes", stats.get("checkpoint_bytes")))
        if counter is not None:
            if self.latest_web is None or counter > self.latest_web:
                if counter > 0:
                    self.last_byte_at = now
                self.latest_web = counter
        if event == "phase":
            phase = stats.get("phase")
            detail = stats.get("detail")
            if isinstance(phase, str) and phase in PHASES:
                self.phase_to(phase, now, detail[:240] if isinstance(detail, str) else "")
        elif event == "token":
            self.last_token_at = now
            self.ple_at = None
            self.phase_to("decode", now)
        elif event == "experts":
            if self.phase not in ("prefill","decode"):
                self.phase_to("prefill",now)
        elif event == "ple_wait":
            self.ple_at = now
        elif event in ("ple", "ple_cache"):
            self.ple_at = None
        elif event in ("load", "prefill", "decode", "download", "download_ready"):
            self.phase_to(event, now)

    def sample(self, now):
        if self.ended is not None or self.last_plot is not None and now - self.last_plot < 0.5:
            return
        self.last_plot = now
        if self.latest_web is not None:
            if self.io_series:
                t, b = self.io_series[-1]
                self.net_trace.append(max(0, (self.latest_web - b) / max(now - t, .001)))
            self.io_series.append((now, self.latest_web))
        tokens = self.received.get("generated_tokens")
        if tokens is not None:
            if self.token_previous is not None:
                t, n = self.token_previous
                self.token_trace.append(max(0, (tokens - n) / max(now - t, .001)))
            self.token_previous = now, tokens

    def finish(self, now):
        self.sample(now)
        self.ended = now
        self.ple_at = None

    def network_rate(self, now):
        if not self.io_series or len(self.io_series) < 2:
            return None
        if self.ended is None and (self.last_byte_at is None or now - self.last_byte_at > 3):
            return 0
        t0, b0 = self.io_series[0]
        t1, b1 = self.io_series[-1]
        return (b1 - b0) / max(t1 - t0, .001)

    def download_eta(self, now):
        total = self.received.get("download_total_bytes")
        if self.ended is not None or self.phase != "download" or not total or self.latest_web is None:
            return None
        rate = self.network_rate(now)
        if rate and 0 < self.latest_web < total and len(self.io_series) >= 3:
            return (total - self.latest_web) / rate
        return None

    def token_eta(self, now):
        n = self.received.get("generated_tokens", 0)
        rate = self.received.get("live_tokens_s", 0)
        if (self.ended is None and self.last_token_at is not None and now - self.last_token_at <= 3
                and 3 <= n < self.token_limit and rate > 0):
            return (self.token_limit - n) / rate
        return None

    def ttft(self):
        t = self.received.get("ttft_s")
        return t + self.received.get("q4_fetch_s", 0) if t is not None else None

