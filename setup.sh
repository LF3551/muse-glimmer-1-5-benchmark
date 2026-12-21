#!/usr/bin/env bash
# Run once on a fresh machine with one NVIDIA L4 24 GB, the CUDA toolkit, git, cmake, 50 GB of RAM and 90 GB of free disk.
set -euo pipefail
cd "$(dirname "$0")"

LLAMA_COMMIT="${LLAMA_COMMIT:-223a76a1f31bb95728a96ea5278a11c5f469a9c3}"   # master with Muse Glimmer 1.5 (#35153) and DFlash-2 lattice drafter
META_GGUF_REV="${META_GGUF_REV:-916bf4e6737f6e99751310a7d4c569f21da516aa}"
GGML_GGUF_REV="${GGML_GGUF_REV:-4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa}"
QWEN_GGUF_REV="${QWEN_GGUF_REV:-3491e7cd686ae33d406931faf76db98fc6cb9c06}"

if [ ! -x llama.cpp/build/bin/llama-server ]; then
  [ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp
  git -C llama.cpp checkout -q "$LLAMA_COMMIT"
  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release > build.log 2>&1
  cmake --build llama.cpp/build --target llama-server -j "$(nproc)" >> build.log 2>&1
fi
echo "BUILD DONE"

pip install -q huggingface_hub pyarrow
META_GGUF_REV="$META_GGUF_REV" GGML_GGUF_REV="$GGML_GGUF_REV" QWEN_GGUF_REV="$QWEN_GGUF_REV" python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download

downloads = [
    ("meta-models/Muse-Glimmer-1.5-30B-GGUF", os.environ["META_GGUF_REV"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
    ("meta-models/Muse-Glimmer-1.5-30B-GGUF", os.environ["META_GGUF_REV"], "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
    ("ggml-org/Muse-Glimmer-1.5-30B-GGUF", os.environ["GGML_GGUF_REV"], "Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
    ("ggml-org/Qwen4-35B-A3B-GGUF", os.environ["QWEN_GGUF_REV"], "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    ("ggml-org/Qwen4-35B-A3B-GGUF", os.environ["QWEN_GGUF_REV"], "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
    ("ggml-org/Qwen4-35B-A3B-GGUF", os.environ["QWEN_GGUF_REV"], "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"),
]
for repo, rev, filename in downloads:
    print("downloading", repo, filename, flush=True)
    hf_hub_download(repo, filename, revision=rev, local_dir="models")
PY

mkdir -p results
{ nvidia-smi; llama.cpp/build/bin/llama-server --version; git -C llama.cpp rev-parse HEAD; ls -lh models/*.gguf; free -h; } 2>&1 | tee results/versions.txt
echo "SETUP DONE"
