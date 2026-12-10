#!/usr/bin/env bash
# Bootstrap the pinned native backend without touching an existing project or its weights.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
backend="${1:-cpu}"
repo="$root/.llama.cpp"
pin=758aae5ae0839f5fffb3aafc3bfa3c1da98269b0
patch="$root/qwen4-ple-web/llama.cpp.patch"
telemetry="$root/qwen4-ple-web/telemetry.patch"
flags=(-DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF)
case "$backend" in
  cpu) ;;
  cuda)   flags+=(-DGGML_CUDA=ON) ;;
  hip)    flags+=(-DGGML_HIP=ON) ;;
  vulkan) flags+=(-DGGML_VULKAN=ON) ;;
  metal)  flags+=(-DGGML_METAL=ON) ;;
  *) echo "Uso: bash build_llama.sh [cpu|cuda|hip|vulkan|metal]" >&2; exit 2 ;;
esac
if [[ ! -e "$repo" ]]; then
  git init -q "$repo"
  git -C "$repo" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [[ ! -d "$repo/.git" ]]; then
  echo "Já existe uma pasta .llama.cpp não inicializada por este script." >&2
  exit 2
fi
head="$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true)"
if [[ -z "$head" ]]; then
  git -C "$repo" fetch --depth=1 origin "$pin"
  git -C "$repo" checkout -q --detach "$pin"
elif [[ "$head" != "$pin" ]]; then
  echo "O checkout .llama.cpp não está no commit esperado; não vou sobrescrevê-lo." >&2
  exit 2
fi
if ! git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
  if git -C "$repo" apply --check "$patch" 2>/dev/null; then
    git -C "$repo" apply "$patch"
  elif git -C "$repo" apply --check "$telemetry" 2>/dev/null; then
    # Upgrade an existing checkout with the previous PLE patch in place.
    # Only our telemetry hunks are changed; revert them if the full patch isn't present.
    git -C "$repo" apply "$telemetry"
    if ! git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
      git -C "$repo" apply --reverse "$telemetry"
      echo "Não reconheci a versão do patch em .llama.cpp; mantive o checkout." >&2
      exit 2
    fi
  else
    echo "O patch não se aplica ao checkout .llama.cpp atual. Nenhum arquivo foi substituído." >&2
    exit 2
  fi
fi
cmake -S "$repo" -B "$repo/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_PLE_WEB=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF "${flags[@]}"
cmake --build "$repo/build" --target llama-completion -j "${JOBS:-4}"
echo "Pronto. Abra com: python3 iw.py"
