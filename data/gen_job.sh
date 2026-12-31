#!/bin/bash
# Runs inside the sglang-neuron image on a trn2.48xlarge: install the plugin at the pinned commit with the patch
# that admits Wan2.1 T2V, download the checkpoint to the node cache, generate every (prompt, seed).
set -euo pipefail
JOB_T0=$(date +%s)
step() { echo "════════ STEP $1 at +$(( $(date +%s) - JOB_T0 )) s ════════"; }
HERE=$(cd "$(dirname "$0")" && pwd)

step "install sglang-neuron $PLUGIN_REF with the Wan2.1 patch"
git clone -q -b "$PLUGIN_BRANCH" "$PLUGIN_REPO" /tmp/sglang-neuron
git -C /tmp/sglang-neuron checkout -q "$PLUGIN_REF"
git -C /tmp/sglang-neuron apply "$HERE/../patches/plugin_allow_wan21.patch"
[ "${SAVE_LATENTS:-0}" = 1 ] && git -C /tmp/sglang-neuron apply "$HERE/../patches/plugin_save_for_training.patch"
PLUGIN_SHA=$(git -C /tmp/sglang-neuron rev-parse --short HEAD)
echo "PROVENANCE sglang-neuron $PLUGIN_SHA + plugin_allow_wan21.patch; repo $(git -C "$HERE/.." rev-parse --short HEAD)"
python3 -m pip uninstall -y -q sglang-neuron 2>&1 | tail -2 || true
python3 -m pip install -q --no-deps --no-build-isolation -e /tmp/sglang-neuron 2>&1 | tail -3
python3 -c 'import importlib.metadata as m; print("PROVENANCE versions:", {p: m.version(p) for p in ("sglang", "sglang-neuron", "torch", "diffusers")})'
export TORCH_NEURONX_NEFF_CACHE_DIR=/cache/wan/neff/$PLUGIN_SHA-${CACHE_KEY:-$NAME} TORCH_NEURONX_HLO_CACHE_DIR=/cache/wan/hlo/$PLUGIN_SHA-${CACHE_KEY:-$NAME} \
  NKI_COMPILE_CACHE_URL=/cache/wan/nki/$PLUGIN_SHA-${CACHE_KEY:-$NAME}
df -h /cache | tail -1

step "download $MODEL_ID"
MODEL_DIR=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))")
echo "MODEL_DIR=$MODEL_DIR ($(du -shL "$MODEL_DIR" | cut -f1))"
cat "$MODEL_DIR/model_index.json"

step "generate"
python3 "$HERE/gen_videos.py" --model "$MODEL_DIR" --name "$NAME" --prompts "$HERE/prompts/${PROMPTS:-gravity3}.txt" \
  --negative "$HERE/prompts/negative.txt" --seeds "$SEEDS" --steps "$STEPS" --guidance "$GUIDANCE" --tp "$TP" \
  --out /cache/wan/videos $([ "${SAVE_LATENTS:-0}" = 1 ] && echo --save-latents --no-frames)
step "done"
