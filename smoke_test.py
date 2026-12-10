"""Compare generated tokens against Transformers on a tiny random Gemma 4."""
import contextlib
import io
import json
import re
import sys
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedTokenizerFast

import engine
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
        ids = torch.tensor([[4]])
        expected = ref.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=3,
                                do_sample=False, eos_token_id=1, pad_token_id=0)
        def serve(request, timeout):
            if isinstance(request, str):
                return (root / request.rsplit("/", 1)[1]).open("rb")
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            assert match
            start, end = map(int, match.groups())
            shard = root / "model.safetensors"
            with shard.open("rb") as stream:
                stream.seek(start)
                response = io.BytesIO(stream.read(end - start + 1))
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{shard.stat().st_size}"}
            return response

        output = io.StringIO()
        diagnostics = io.StringIO()
        with patch("engine.urlopen", serve), patch.object(sys, "argv", [
            "engine.py", "generate", "--prompt", "hello", "--max-new-tokens", "3"
        ]), contextlib.redirect_stdout(output), contextlib.redirect_stderr(diagnostics):
            engine.main()
        stats = next(json.loads(line) for line in diagnostics.getvalue().splitlines() if line.startswith("{"))
        assert stats["token_ids"] == expected[0, 1:].tolist()
        result = output.getvalue()
        assert result.strip() == tok.decode(expected[0, 1:], skip_special_tokens=True).strip()
        print("Tiny Gemma generation matched:", repr(result.strip()))


if __name__ == "__main__":
    main()
