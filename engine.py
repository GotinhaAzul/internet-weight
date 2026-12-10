"""CPU text inference with demand-paged Gemma 4 weights."""
import argparse
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO = "google/gemma-4-E4B-it"
REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
PREFIX = "model.language_model."


class Weights:
    def __init__(self, directory=None):
        self.path = Path(directory) / "model.safetensors" if directory else None
        self.bytes_read = 0
        self.requests = 0
        self.size = None
        length = int.from_bytes(self.read(0, 8), "little")
        if not 2 <= length <= 32_000_000:
            raise ValueError("Invalid safetensors header size")
        self.header = json.loads(self.read(8, length))
        self.base = 8 + length

    def read(self, start, length):
        end = start + length - 1
        if self.path:
            with self.path.open("rb") as f:
                f.seek(start)
                data = f.read(length)
        else:
            url = f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors?r={start}"
            if start >= getattr(self, "base", 2**63):
                url += f"-{end}"
            req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            for attempt in range(3):
                try:
                    response = urlopen(req, timeout=40)
                    break
                except (URLError, TimeoutError) as exc:
                    if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                        raise IOError(f"Cannot fetch checkpoint bytes {start}-{end}: {exc}") from exc
                    time.sleep(2 ** attempt)
            with response:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end):
                    raise IOError("Server did not honor the requested byte range")
                size = int(match[3])
                if end >= size or self.size not in (None, size):
                    raise IOError("Inconsistent checkpoint size")
                self.size = size
                data = response.read(length + 1)
        if len(data) != length:
            raise IOError("Incomplete checkpoint range")
        self.bytes_read += length
        self.requests += 1
        return data

    def slice(self, name, first=None, count=None):
        info = self.header[PREFIX + name]
        shape = info["shape"]
        lo, hi = info["data_offsets"]
        width = {"BF16": 2, "F32": 4, "F16": 2}[info["dtype"]]
        if hi - lo != math.prod(shape) * width:
            raise ValueError(f"Invalid tensor length: {name}")
        if first is not None:
            if first < 0 or count <= 0 or first + count > shape[0]:
                raise ValueError(f"Invalid rows for {name}")
            stride = math.prod(shape[1:]) * width
            lo, hi = lo + first * stride, lo + (first + count) * stride
            shape = [count, *shape[1:]]
        return self.read(self.base + lo, hi - lo), shape, info["dtype"]


def build_model(config, weights):
    import torch
    from transformers import Gemma4ForCausalLM

    def tensor(key, first=None, count=None):
        raw, shape, kind = weights.slice(key, first, count)
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[kind]
        return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).to(torch.bfloat16)

    config._attn_implementation = "eager"
    with torch.device('meta'):
        model = Gemma4ForCausalLM(config)
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    model.eval()

    def embedding(key, scale):
        def forward(ids):
            unique, inverse = ids.unique(return_inverse=True)
            rows = torch.cat([tensor(key, i, 1) for i in unique.tolist()])
            return rows[inverse] * scale.to(rows.dtype)
        return forward

    for name in ("embed_tokens", "embed_tokens_per_layer"):
        module = getattr(model.model, name)
        module.forward = embedding(name + ".weight", torch.tensor(module.scalar_embed_scale))

    def head(hidden):
        key = "embed_tokens.weight"
        rows = config.vocab_size
        parts = [torch.nn.functional.linear(hidden, tensor(key, i, min(8192, rows-i)))
                 for i in range(0, rows, 8192)]
        return torch.cat(parts, dim=-1)

    model.lm_head.forward = head

    def page(module, entries):
        def load(*_):
            for owner, name, original, key in entries:
                value = tensor(key)
                if value.shape != original.shape:
                    raise ValueError(f"Shape mismatch: {key}")
                if isinstance(original, torch.nn.Parameter):
                    value = torch.nn.Parameter(value, requires_grad=False)
                setattr(owner, name, value)

        def release(*_):
            for owner, name, original, _key in entries:
                setattr(owner, name, original)

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release, always_call=True)

    groups = {}
    for key in model.model.state_dict():
        if key in ("embed_tokens.weight", "embed_tokens_per_layer.weight"):
            continue
        path, name = key.rsplit(".", 1)
        owner = model.model.get_submodule(path)
        group = ".".join(path.split(".")[:2]) if path.startswith("layers.") else path
        if path.startswith("layers.") and path.endswith((".self_attn.k_norm", ".self_attn.k_proj", ".self_attn.v_proj")):
            if model.model.get_submodule(group).self_attn.is_kv_shared_layer:
                continue
        if PREFIX + key not in weights.header:
            raise KeyError(f"Missing checkpoint weight: {key}")
        groups.setdefault(group, []).append((owner, name, getattr(owner, name), key))
    for group, entries in groups.items():
        page(model.model.get_submodule(group), entries)
    return model


def main(reference_directory=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["probe", "generate"])
    cli.add_argument("--row", type=int, default=2)
    cli.add_argument("--prompt", default="Quanto é dois mais dois?")
    cli.add_argument("--max-new-tokens", type=int, default=1)
    args = cli.parse_args()
    if args.max_new_tokens < 1:
        cli.error("--max-new-tokens must be positive")
    started = time.perf_counter()
    w = Weights(reference_directory)
    if args.action == "probe":
        import hashlib
        data, shape, dtype = w.slice("embed_tokens.weight", args.row, 1)
        print(json.dumps(dict(row=args.row, shape=shape, dtype=dtype, sha256=hashlib.sha256(data).hexdigest())))
    else:
        import torch
        from transformers import AutoConfig, AutoTokenizer
        with TemporaryDirectory() as tmp:
            source = reference_directory or tmp
            if not reference_directory:
                for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{filename}"
                    with urlopen(url, timeout=90) as response:
                        Path(tmp, filename).write_bytes(response.read())
            cfg = AutoConfig.from_pretrained(source, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = build_model(cfg.text_config, w)
        ids = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                            add_generation_prompt=True, tokenize=True,
                                            return_tensors="pt", return_dict=False)
        # Keep generation inputs on CPU even though inactive parameters live on meta.
        class TokenTiming:
            first = None
            calls = 0

            def put(self, tokens):
                # Transformers sends the prompt first, then one token per call.
                if self.calls == 1:
                    self.first = time.perf_counter()
                self.calls += 1

            def end(self):
                pass

        timing = TokenTiming()
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=args.max_new_tokens, do_sample=False, streamer=timing,
                                 eos_token_id=cfg.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        elapsed = time.perf_counter() - started
        count = out.shape[1] - ids.shape[1]
        if sys.platform == "win32":
            import psutil
            peak = psutil.Process().memory_info().peak_wset
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
        print(json.dumps(dict(token_ids=out[0, ids.shape[1]:].tolist(), ttft_s=timing.first-started,
                              end_to_end_tokens_s=count/elapsed, peak_rss_bytes=peak)), file=sys.stderr)
        print(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    print(f"{w.bytes_read} checkpoint bytes in {w.requests} range reads", file=sys.stderr)


if __name__ == "__main__":
    main()
