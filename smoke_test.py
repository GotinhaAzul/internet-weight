"""Compare generated tokens against Transformers on a tiny random Gemma 4."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import sys
import subprocess
from threading import Event, Thread
from urllib.parse import urlsplit
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedTokenizerFast

from engine import PREFIX


def main():
    torch.manual_seed(42)
    words = {word: i for i, word in enumerate(["<pad>", "<eos>", "<bos>", "<unk>", "hello", "world"])}
    raw = Tokenizer(WordLevel(words, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = "{{ messages[0]['content'] }}"
    c = Gemma4TextConfig(vocab_size=6, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
                         hidden_size_per_layer_input=8, vocab_size_per_layer_input=6,
                         layer_types=["sliding_attention", "full_attention"], num_kv_shared_layers=0)
    c._attn_implementation = "eager"
    ref = Gemma4ForCausalLM(c).to(torch.bfloat16).eval()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = Gemma4Config(text_config=c.to_dict(), eos_token_id=1)
        cfg.save_pretrained(root)
        tok.save_pretrained(root)
        save_file({PREFIX + k: v for k, v in ref.model.state_dict().items()}, root / "model.safetensors")
        ids = torch.tensor([[4, 5, 4]])
        expected = ref.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=3,
                                do_sample=False, eos_token_id=1, pad_token_id=0)
        shard = (root / "model.safetensors").read_bytes()
        header_end = 8 + int.from_bytes(shard[:8], "little")
        header = json.loads(shard[8:header_end])
        first_layer_start = header_end + min(v["data_offsets"][0] for k, v in header.items()
                                             if k.startswith(PREFIX + "layers.0."))
        layer_gate = Event()
        next_layer_start = header_end + min(v["data_offsets"][0] for k, v in header.items()
                                            if k.startswith(PREFIX + "layers.1."))
        auxiliary_start = header_end + min(header[PREFIX + key]["data_offsets"][0] for key in (
            "norm.weight", "per_layer_model_projection.weight", "per_layer_projection_norm.weight"
        ))
        requests = []
        changed_web_ranges = set()

        class Origin(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                lane, _, resource = urlsplit(self.path).path.lstrip("/").partition("/")
                if resource == "model.safetensors":
                    match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                    if not match:
                        self.send_error(416)
                        return
                    start, end = map(int, match.groups())
                    requests.append((lane, start, end))
                    if (lane == "unavailable" and start > 8) or (
                        (lane == "missing-next-layer" and start == next_layer_start)
                        or (lane == "missing-auxiliary" and start == auxiliary_start)
                    ):
                        self.send_error(404)
                        return
                    if lane == "no-range" and start > 8:
                        self.send_response(200)
                        self.end_headers()
                        return
                    if not 0 <= start <= end < len(shard):
                        self.send_error(416)
                        return
                    if lane == "dashboard" and start == first_layer_start:
                        layer_gate.wait(20)
                    body = shard[start:end + 1]
                    if (lane, start, end - start + 1) in changed_web_ranges:
                        body = bytes([body[0] ^ 2]) + body[1:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(shard)}")
                elif resource in {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}:
                    body = (root / resource).read_bytes()
                    self.send_response(200)
                else:
                    self.send_error(404)
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server, TemporaryDirectory() as client:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def cli(lane, *options):
                    return subprocess.run([
                        sys.executable, str(Path(__file__).with_name("engine.py").resolve()), "generate",
                        "--base-url", f"http://127.0.0.1:{server.server_port}/{lane}",
                        "--prompt", "hello world hello", "--max-new-tokens", "3", *options,
                    ], cwd=client, text=True, capture_output=True, timeout=90)

                if "--dashboard" in sys.argv[1:]:
                    from test_dashboard import check_pty
                    check_pty([sys.executable, str(Path(__file__).with_name("iw.py")), "--model", "gemma",
                               "--source", "web", "--origin", f"http://127.0.0.1:{server.server_port}/dashboard",
                               "--prompt", "hello world hello", "--tokens", "3", "--threads", "2"], layer_gate)

                good = cli("good")
                assert good.returncode == 0, good.stderr
                stats = next(json.loads(line) for line in good.stderr.splitlines() if line.startswith("{"))
                assert stats["token_ids"] == expected[0, ids.shape[1]:].tolist(), stats
                assert good.stdout.strip() == tok.decode(expected[0, ids.shape[1]:], skip_special_tokens=True).strip()
                good_ranges = [(a, b) for lane, a, b in requests if lane == "good"]
                assert stats["range_requests"] == len(good_ranges)
                assert stats["checkpoint_bytes"] == sum(b - a + 1 for a, b in good_ranges)
                assert all((a, b) != (0, len(shard) - 1) for a, b in good_ranges)
                assert not list(Path(client).glob("**/*.safetensors"))
                print("OK: HTTP 206, local token parity, and measured ranges:", stats["token_ids"])

                start = len(requests)
                disk = subprocess.run([sys.executable, str(Path(__file__).with_name("iw.py").resolve()),
                    "run", "--model", "gemma", "--source", "disk", "--path", str(root),
                    "--prompt", "hello world hello", "--tokens", "3", "--ram-mib", "1",
                    "--threads", "2"], cwd=client, capture_output=True, text=True, timeout=90)
                assert disk.returncode == 0, disk.stderr
                ds = next(json.loads(line) for line in disk.stderr.splitlines() if line.startswith("{"))
                assert ds["weight_source"] == "disk" and ds["checkpoint_bytes"] == 0 and len(requests) == start
                assert ds["ram_hits"] > 0 and 0 < ds["ram_cache_bytes"] <= 1024**2
                assert ds["token_ids"] == stats["token_ids"] and disk.stdout.strip() == good.stdout.strip()
                print("OK: launcher disk + RAM cache, offline, same tokens:", ds["token_ids"])

                cached_web = cli("ram-web", "--ram-cache-mib", "1")
                assert cached_web.returncode == 0, cached_web.stderr
                rs = next(json.loads(line) for line in cached_web.stderr.splitlines() if line.startswith("{"))
                assert rs["token_ids"] == stats["token_ids"]
                assert rs["ram_hit_bytes"] > 0
                assert rs["checkpoint_bytes"] + rs["ram_hit_bytes"] == stats["checkpoint_bytes"]
                assert rs["range_requests"] < stats["range_requests"] and not list(Path(client).glob("**/*.safetensors"))
                print(f"OK: web + RAM: {stats['range_requests']} -> {rs['range_requests']} requests, identical tokens")


                engine_file = Path(__file__).with_name("engine.py").resolve()
                pinned_origin = f"http://127.0.0.1:{server.server_port}/pinned"
                pinned = subprocess.run([
                    sys.executable, "-c",
                    f"import sys; sys.path.insert(0, {str(engine_file.parent)!r}); import engine; "
                    f"engine.BASE_URL={pinned_origin!r}; engine.PINNED_HEADER_BYTES={header_end}; engine.main()",
                    "generate", "--base-url", pinned_origin,
                    "--prompt", "hello world hello", "--max-new-tokens", "3",
                ], cwd=client, text=True, capture_output=True, timeout=90)
                assert pinned.returncode == 0, pinned.stderr
                ps = next(json.loads(line) for line in pinned.stderr.splitlines() if line.startswith("{"))
                pinned_reads = [(a, b) for lane, a, b in requests if lane == "pinned"]
                assert (0, header_end - 1) in pinned_reads, pinned_reads
                assert (0, 7) not in pinned_reads and (8, header_end - 1) not in pinned_reads
                assert ps["token_ids"] == stats["token_ids"], ps
                assert ps["checkpoint_bytes"] == stats["checkpoint_bytes"], ps
                assert ps["range_requests"] == stats["range_requests"] - 1, ps
                print("OK: pinned header uses one request, same model bytes and tokens:", ps["token_ids"])

                cache_dir = Path(client) / "weights"
                origin = f"http://127.0.0.1:{server.server_port}/hybrid"
                def hybrid(action, *opts):
                    return subprocess.run([
                        sys.executable, str(engine_file), action, "--cache-dir", str(cache_dir),
                        "--base-url", origin, *opts,
                    ], cwd=client, text=True, capture_output=True, timeout=90)

                warm_start = len(requests)
                warmed = hybrid("warm", "--cache-mib", "0.025")
                assert warmed.returncode == 0, warmed.stderr
                ws = json.loads(warmed.stdout)
                manifest = json.loads((cache_dir / "manifest.json").read_text())
                assert 0 < ws["cached_bytes"] <= int(0.025 * 1024**2), ws
                assert sum(p.stat().st_size for p in cache_dir.glob("*.bin")) == ws["cached_bytes"]
                cached = {tuple(map(int, key.split("-"))) for key in manifest["ranges"]}
                warm_reads = [(a, b - a + 1) for _, a, b in requests[warm_start:]]
                assert set(warm_reads) == cached | {(0, 8), (8, header_end - 8)}
                def hybrid_generate():
                    t = len(requests)
                    result = hybrid("generate", "--prompt", "hello world hello", "--max-new-tokens", "3")
                    assert result.returncode == 0, result.stderr
                    row = next(json.loads(line) for line in result.stderr.splitlines() if line.startswith("{"))
                    assert row["token_ids"] == stats["token_ids"], row
                    assert row["checkpoint_bytes"] + row["local_checkpoint_bytes"] == stats["checkpoint_bytes"], row
                    return row, [(a, b - a + 1) for _, a, b in requests[t:]]

                hs, web = hybrid_generate()
                assert hs["local_checkpoint_bytes"] > 0 and hs["checkpoint_bytes"] > 0
                assert not cached.intersection(web), web
                damaged = next(iter(cached))
                file = cache_dir / f"{damaged[0]}-{damaged[1]}.bin"
                data = file.read_bytes()
                file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
                recovered, fallback_web = hybrid_generate()
                assert recovered["local_cache_fallbacks"] > 0 and damaged in fallback_web
                assert file.read_bytes() != data  # generate never rewrites cache files
                changed_web_ranges.add(("hybrid", *damaged))
                rejected = hybrid("generate", "--prompt", "hello world hello", "--max-new-tokens", "3")
                assert rejected.returncode != 0 and not rejected.stdout
                assert "HTTP hash does not match manifest" in rejected.stderr, rejected.stderr
                print("OK: bounded hybrid cache, token parity and SHA-256 fallback:", hs["token_ids"])

                ahead = cli("prefetch", "--prefetch-next-layer")
                assert ahead.returncode == 0, ahead.stderr
                ahead_stats = next(json.loads(line) for line in ahead.stderr.splitlines() if line.startswith("{"))
                assert ahead_stats["prefetched_layers"] == len(stats["token_ids"]), ahead_stats
                assert ahead_stats["token_ids"] == stats["token_ids"], ahead_stats
                assert ahead_stats["checkpoint_bytes"] == stats["checkpoint_bytes"], ahead_stats
                assert sorted((a, b) for lane, a, b in requests if lane == "prefetch") == sorted(good_ranges)
                assert not list(Path(client).glob("**/*.safetensors"))
                print("OK: prefetch preserves the tokens and exact set of HTTP reads:", ahead_stats["token_ids"])

                deeper = cli("deeper", "--prefetch-next-layer", "--prefetch-depth", "6",
                             "--prefetch-mib", "1152",
                             "--decoder-page-mib", "192", "--head-page-rows", "16384")
                assert deeper.returncode == 0, deeper.stderr
                deeper_stats = next(json.loads(line) for line in deeper.stderr.splitlines() if line.startswith("{"))
                assert deeper_stats["token_ids"] == stats["token_ids"], deeper_stats
                assert sorted((a, b) for lane, a, b in requests if lane == "deeper") == sorted(good_ranges)
                print("OK: deeper lookahead preserves tokens and ranges:", deeper_stats["token_ids"])

                combined = cli("combined", "--overlap-startup", "--embedding-mode", "merged")
                assert combined.returncode == 0, combined.stderr
                combined_stats = next(json.loads(line) for line in combined.stderr.splitlines() if line.startswith("{"))
                assert combined_stats["token_ids"] == stats["token_ids"], combined_stats
                assert combined_stats["startup_s"] > 0
                assert combined_stats["range_requests"] == stats["range_requests"] - 2, combined_stats
                assert combined_stats["checkpoint_bytes"] == stats["checkpoint_bytes"], combined_stats
                print("OK: overlapped startup and merged embeddings preserve tokens:", combined_stats["token_ids"])

                aux = cli("aux", "--overlap-startup", "--embedding-mode", "merged", "--prefetch-auxiliary")
                assert aux.returncode == 0, aux.stderr
                aux_stats = next(json.loads(line) for line in aux.stderr.splitlines() if line.startswith("{"))
                assert aux_stats["token_ids"] == combined_stats["token_ids"], aux_stats
                assert aux_stats["auxiliary_prefetched"] == 3 * len(aux_stats["token_ids"]), aux_stats
                assert aux_stats["prefetch_peak_bytes"] == aux_stats["auxiliary_prefetch_bytes"]
                assert aux_stats["checkpoint_bytes"] == combined_stats["checkpoint_bytes"], aux_stats
                for key in ("embedding_requests", "embedding_bytes"):
                    assert aux_stats[key] == combined_stats[key], aux_stats
                assert aux_stats["auxiliary_prefetch_requests"] == len(aux_stats["token_ids"]), aux_stats
                assert aux_stats["range_requests"] == combined_stats["range_requests"] - 2 * len(aux_stats["token_ids"])
                print("OK: auxiliary lookahead preserves tokens and bytes with fewer requests:", aux_stats["token_ids"])

                for lane, error in (("unavailable", "404"), ("no-range", "did not honor byte range"),
                                    ("missing-next-layer", "404"), ("missing-auxiliary", "404")):
                    options = ("--prefetch-next-layer",) if lane == "missing-next-layer" else ()
                    if lane == "missing-auxiliary":
                        options = ("--prefetch-auxiliary",)
                    bad = cli(lane, *options)
                    assert bad.returncode != 0 and error in bad.stderr and not bad.stdout, bad
                    assert "Traceback" not in bad.stderr, bad.stderr
                    print("OK: CLI fails clearly with", lane)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
