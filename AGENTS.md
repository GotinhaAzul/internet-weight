# internet-weight

This project does **not** follow the machine-wide rules in `~/AGENTS.md`
(the "original machine rules"). This file and any project docs take
precedence for work done here.

Project-specific rules:

- **Nothing leaves this directory.** All caches, temp files, downloads and
  outputs stay under the project root. When running tools here, point their
  cache/temp env vars inward, e.g.:
  `HF_HOME=$PWD/.hf XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD/.tmp`.
- Model weights live in `models/<model-name>/` (downloaded with
  `hf download <repo> --local-dir models/<model-name>`).

## Installed models

| Model | Path | Notes |
|---|---|---|
| `google/gemma-4-E4B-it` | `models/gemma-4-E4B-it/` | Gemma 4 E4B instruct, multimodal (text/image/audio), BF16 safetensors |
