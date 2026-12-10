"""CLI integration: a sharded MoE checkpoint served exclusively as exact HTTP ranges."""
from collections import Counter
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit
from unittest.mock import patch

import moe_weights

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedTokenizerFast

from engine import build_model
from moe_weights import BLOCK, PREFIX, ShardedWeights


def main():
    torch.set_num_threads(2)
    torch.manual_seed(118)
    words = {word: i for i, word in enumerate(("<pad>", "<eos>", "<bos>", "<unk>", "hello", "world"))}
    raw = Tokenizer(WordLevel(words, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = "{{ messages[0]['content'] }}"
    c = Gemma4TextConfig(vocab_size=6, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
                        hidden_size_per_layer_input=0, enable_moe_block=True, num_experts=8,
                        moe_intermediate_size=32, top_k_experts=2,
                        layer_types=["sliding_attention", "full_attention"], num_kv_shared_layers=0)
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    ref = Gemma4ForCausalLM(c).to(torch.bfloat16).eval()
    with ExitStack() as stack, torch.inference_mode():
        root = Path(stack.enter_context(TemporaryDirectory()))
        run_dir = Path(stack.enter_context(TemporaryDirectory()))
        Gemma4Config(text_config=c.to_dict(), eos_token_id=1).save_pretrained(root)
        tok.save_pretrained(root)
        partitions = [{}, {}]
        names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        state = ref.model.state_dict()
        for key, value in state.items():
            partitions[1 if key.startswith("layers.1.") else 0][PREFIX+key] = value
        weight_map = {}
        content = {}
        for name, weights in zip(names, partitions):
            save_file(weights, root/name)
            content[name] = (root/name).read_bytes()
            weight_map.update(dict.fromkeys(weights, name))
        (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        requests = []

        class Origin(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                name = Path(urlsplit(self.path).path).name
                if name in content:
                    match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                    if not match:
                        self.send_error(416)
                        return
                    start, end = map(int, match.groups())
                    raw = content[name]
                    if not 0 <= start <= end < len(raw):
                        self.send_error(416)
                        return
                    requests.append((name, start, end))
                    body = raw[start:end+1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
                elif (root/name).is_file():
                    body = (root/name).read_bytes()
                    self.send_response(200)
                else:
                    self.send_error(404)
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Origin))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        ids = torch.tensor([[4]])
        kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2,
                      do_sample=False, eos_token_id=1, pad_token_id=0, output_scores=True,
                      return_dict_in_generate=True)
        expected = ref.generate(**kwargs)
        trace = run_dir/"raw.jsonl"
        cli = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("engine.py").resolve()), "generate",
             "--moe", "--base-url", base, "--trace-jsonl", str(trace), "--raw-prompt",
             "--prompt", "hello", "--max-new-tokens", "2", "--threads", "2",
             "--prefetch-next-layer", "--overlap-startup", "--moe-rolling",
             "--moe-head-prefetch-mib", "384"], cwd=run_dir,
            capture_output=True, text=True, timeout=90)
        assert cli.returncode == 0, cli.stderr
        stats = next(json.loads(line) for line in cli.stderr.splitlines() if line.startswith("{"))
        assert stats["token_ids"] == expected.sequences[0, 1:].tolist(), stats
        assert stats["moe_head_prefetch_payload_bytes"] == c.vocab_size*c.hidden_size*2, stats
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        observed = Counter(requests)
        traced = Counter((row["shard"], row["start"], row["end"]) for row in rows if row["event"] == "http")
        assert observed == traced, (observed, traced)
        routes = [row for row in rows if row["event"] == "route"]
        assert len(routes) == 2*len(expected.scores)
        needed = Counter()
        for route in routes:
            assert route["top_k"] == len(route["expert_ids"]) == 2
            assert route["expert_ids"] == sorted(set(route["selected_ids_by_token"][0]))
            for interval in route["ranges"]:
                shard, start = divmod(interval["virtual_start"], BLOCK)
                needed[names[shard], start, start+interval["bytes"]-1] += 1
        assert all(observed[key] == count for key, count in needed.items())
        for name, raw in content.items():
            end = int.from_bytes(raw[:8], "little")+8
            header = json.loads(raw[8:end])
            for key, meta in header.items():
                if ".experts." not in key:
                    continue
                lo, hi = [end+j for j in meta["data_offsets"]]
                for req, count in observed.items():
                    shard, a, b = req
                    if shard == name and a < hi and b >= lo:
                        assert needed[req] == count, ("unrouted bytes on wire", key, req)
        assert not list(run_dir.glob("**/*.safetensors"))
        print(f"CLI: {len(routes)} routed layer passes; same token IDs {stats['token_ids']}; exactly selected expert ranges over HTTP 206.")

        weights = ShardedWeights(base)
        with ThreadPoolExecutor(max_workers=4) as pool, ThreadPoolExecutor(max_workers=2) as hp:
            model = build_model(c, weights, pool, 4, prefetch=True, moe_rolling=True,
                                moe_head_bytes=384*1024**2, head_pool=hp)
            actual = model.generate(**kwargs)
        assert len(actual.scores) == len(expected.scores)
        assert all(torch.equal(a, b) for a, b in zip(actual.scores, expected.scores)), "MoE logits differ"
        print("Reference: all scores match bit-for-bit with the resident Transformers model.")

        manifest = {}
        for name, data in content.items():
            n = int.from_bytes(data[:8], "little")+8
            manifest[name] = (n, len(data), hashlib.sha256(data[8:n]).hexdigest())
        start = len(requests)
        with patch.object(moe_weights, "BASE", base), patch.object(moe_weights, "PINNED_HEADERS", manifest):
            pinned = ShardedWeights(base, fast_header=True)
            assert sorted(requests[start:]) == sorted((n,0,v[0]-1) for n,v in manifest.items())
            assert pinned.header == weights.header
            pinned.close()
            wrong = names[0]
            manifest[wrong] = (*manifest[wrong][:2], "0"*64)
            try:
                ShardedWeights(base, fast_header=True)
            except ValueError as exc:
                assert "header verification failed" in str(exc)
            else:
                raise AssertionError("bad pinned digest was accepted")
        print("Header fast path: exactly one HTTP Range per shard, rejects wrong SHA-256.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
