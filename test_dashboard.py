"""Test ETA rules; smoke_test.py --dashboard also drives a real terminal and backend."""
import os
import subprocess
import time

from iw_dashboard import Dashboard
from iw_tui import display_frame


def check_state():
    dash = Dashboard(token_limit=10, now=1)
    dash.apply({"iw_event": "phase", "phase": "weights", "detail": "Camada 1/2"}, 1)
    dash.apply({"iw_event": "io", "web_received_bytes": 50, "web_inflight": 2}, 2)
    assert dash.phase == "weights" and dash.download_eta(2) is None
    dash.apply({"iw_event": "ple_wait"}, 3)
    assert "Buscando linhas PLE" in display_frame(dash, 3, 80, 25)[0][1]
    dash.apply({"iw_event": "ple", "checkpoint_bytes": 55}, 4)
    assert dash.phase == "weights" and dash.ple_at is None
    # An unknown length must never be inferred from the HTTP object's full size.
    dash.apply({"iw_event": "io", "checkpoint_size": 100}, 4)
    assert dash.download_eta(4) is None
    dash = Dashboard(token_limit=10, now=5)
    for t, received in [(5, 0), (6, 100), (7, 200)]:
        dash.apply({"iw_event": "download", "checkpoint_bytes": received, "download_total_bytes": 600}, t)
        dash.sample(t)
    assert dash.download_eta(7) == 4
    assert dash.download_eta(11) is None  # old throughput is not a promise
    assert "ETA 4 s" in " ".join(x for _, x in display_frame(dash, 7, 80, 25))
    dash.apply({"iw_event": "token", "generated_tokens": 2, "live_tokens_s": 5}, 12)
    assert dash.token_eta(12) is None
    dash.apply({"iw_event": "token", "generated_tokens": 3, "live_tokens_s": 5}, 13)
    assert dash.token_eta(13) == 1.4
    assert dash.token_eta(17) is None
    dash.finish(14)
    assert dash.token_eta(14) is None
    print("OK: ETA requires a real budget and fresh samples; I/O does not replace the active phase.")


def check_pty(cmd, gate):
    import fcntl
    import pty
    import select
    import struct
    import termios

    m, s = pty.openpty()
    fcntl.ioctl(s, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 124, 0, 0))
    proc = subprocess.Popen(cmd, stdin=s, stdout=s, stderr=s,
                            env={**os.environ, "TERM": "xterm-256color"})
    os.close(s)
    seen = bytearray()

    def wait_for(marker):
        start = time.monotonic()
        while marker not in seen and time.monotonic() - start < 15:
            if select.select([m], [], [], 0.2)[0]:
                try:
                    seen.extend(os.read(m, 65536))
                except OSError:
                    break
        assert marker in seen, seen[-4000:]

    try:
        wait_for(b"CONFIGURA")
        os.write(m, b"r")
        # The real server has not returned this layer's weights yet. If the
        # backend never reports the phase, the test times out before release.
        wait_for(b"Camada 1/2")
        wait_for(b"Web:")
        assert "Concluído".encode() not in seen
        gate.set()
        wait_for("Concluído".encode())
        os.write(m, b"dq")
        assert proc.wait(timeout=5) == 0
        print("OK: real terminal showed layer 1/2 during an HTTP wait, then completed inference.")
    finally:
        gate.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(m)


if __name__ == "__main__":
    check_state()
