"""Independent, fully local Transformers reference; not part of web inference."""
import argparse
import json

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint")
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--max-new-tokens", type=int, default=1)
    args = cli.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        tokenize=True, return_tensors="pt", return_dict=False,
    )
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens,
            do_sample=False, eos_token_id=model.config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
    tokens = out[0, ids.shape[1]:].tolist()
    print(json.dumps({"token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
