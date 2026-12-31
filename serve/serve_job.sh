#!/bin/bash
# Runs inside the sglang-neuron image on a trn2.48xlarge: install the plugin at the pinned commit with the Wan2.1
# patch, download the checkpoint to the node cache, and serve it with SGLang Diffusion's OpenAI videos API on the
# address in SERVE_HOST (k8s/*-deploy.yaml: the pod address behind a ClusterIP Service).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
git clone -q -b "$PLUGIN_BRANCH" "$PLUGIN_REPO" /tmp/sglang-neuron
git -C /tmp/sglang-neuron checkout -q "$PLUGIN_REF"
git -C /tmp/sglang-neuron apply "$HERE/../patches/plugin_allow_wan21.patch"
PLUGIN_SHA=$(git -C /tmp/sglang-neuron rev-parse --short HEAD)
echo "PROVENANCE sglang-neuron $PLUGIN_SHA + plugin_allow_wan21.patch; repo $(git -C "$HERE/.." rev-parse --short HEAD)"
python3 -m pip uninstall -y -q sglang-neuron 2>&1 | tail -2 || true
python3 -m pip install -q --no-deps --no-build-isolation -e /tmp/sglang-neuron 2>&1 | tail -3
export TORCH_NEURONX_NEFF_CACHE_DIR=/cache/wan/neff/$PLUGIN_SHA-$CACHE_KEY TORCH_NEURONX_HLO_CACHE_DIR=/cache/wan/hlo/$PLUGIN_SHA-$CACHE_KEY \
  NKI_COMPILE_CACHE_URL=/cache/wan/nki/$PLUGIN_SHA-$CACHE_KEY
MODEL_DIR=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))")
if [ -n "${TRANSFORMER_DIR:-}" ]; then   # a trained student: the base pipeline with its transformer swapped in
  mkdir -p /tmp/model
  for f in "$MODEL_DIR"/*; do [ "$(basename "$f")" = transformer ] || ln -sfn "$f" /tmp/model/; done
  ln -sfn "$TRANSFORMER_DIR" /tmp/model/transformer
  ls -la /tmp/model /tmp/model/transformer/
  MODEL_DIR=/tmp/model
fi
echo "RANKS ${SERVE_NGPU:-64} TP ${SERVE_TP:-4} CFG 2 VAE_PP ${SGLANG_NEURON_WAN_VAE_PATCH_PARALLEL_SIZE:-}"
echo "SERVING $MODEL_ID (transformer ${TRANSFORMER_DIR:-base}) from $MODEL_DIR on ${SERVE_HOST:-127.0.0.1}:30000"
exec sglang serve --model-path "$MODEL_DIR" --num-gpus "${SERVE_NGPU:-64}" --tp-size "${SERVE_TP:-4}" --cfg-parallel-size 2 \
  --host "${SERVE_HOST:-127.0.0.1}" --port 30000 --warmup-mode request
