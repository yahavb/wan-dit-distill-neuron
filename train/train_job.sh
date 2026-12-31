#!/bin/bash
# Runs in the torch-neuronx DLC on a trn2.48xlarge: the Wan2.1-T2V-1.3B student fine-tuned with flow matching on the
# 14B teacher's latents (TorchTitan, torchtitan_neuron.recipes.wan21). The Python env is a venv built once per node
# on the node cache, on top of the image's torch and torch-neuronx.
set -euo pipefail
JOB_T0=$(date +%s)
step() { echo "════════ STEP $1 at +$(( $(date +%s) - JOB_T0 )) s ════════"; }
HERE=$(cd "$(dirname "$0")" && pwd); REPO_DIR=$(dirname "$HERE")
PY=/var/venvs/wan-py314/bin/python
if [ ! -f /var/venvs/wan-py314/.ready ]; then
  step "build trainer venv"
  /usr/local/bin/python3 -m venv --system-site-packages /var/venvs/wan-py314
  "$PY" -c 'import torch,torch_neuronx;print(f"torch=={torch.__version__}\ntorch-neuronx=={torch_neuronx.__version__}")' > /tmp/pin.txt
  SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 "$PY" -m pip install -q -c /tmp/pin.txt -r "$HERE/trainer_requirements.txt"
  touch /var/venvs/wan-py314/.ready
fi
# run_train.sh calls torchrun; the venv has none, so point it at the venv's python
mkdir -p /tmp/bin && printf '#!/bin/bash\nexec %s -m torch.distributed.run "$@"\n' "$PY" > /tmp/bin/torchrun && chmod +x /tmp/bin/torchrun
export PATH=/tmp/bin:$(dirname "$PY"):$PATH

step "clone TorchTitan and add the Wan2.1 model and recipe from this repo"
git clone -q "https://${GITHUB_TOKEN:+x-access-token:$GITHUB_TOKEN@}github.com/$TT_REPO.git" /tmp/tt
[ -n "${TT_REF:-}" ] && git -C /tmp/tt checkout -q "$TT_REF"
unset GITHUB_TOKEN
cp -r "$REPO_DIR/torchtitan/." /tmp/tt/
git -C /tmp/tt apply --check "$REPO_DIR/patches/torchtitan_dcp_gloo_collectives.patch" 2>/dev/null \
  && git -C /tmp/tt apply "$REPO_DIR/patches/torchtitan_dcp_gloo_collectives.patch" || echo "dcp gloo patch already present"
echo "PROVENANCE torchtitan $(git -C /tmp/tt rev-parse --short HEAD) — $(git -C /tmp/tt log -1 --pretty=%s)"
"$PY" -c 'import torch, torch_neuronx; print("PROVENANCE torch", torch.__version__, "torch_neuronx", torch_neuronx.__version__)' 2>&1 | grep PROVENANCE || true

step "teacher samples to local disk"
mkdir -p /data/teacher
find /data/teacher -maxdepth 1 -type l -delete
for t in ${TEACHER_SETS//,/ }; do   # teacher runs made on this node by data/gen-job.yaml with SAVE_LATENTS=1
  ln -sfn "/node/wan/videos/$t" "/data/teacher/$t"
done
ls -la /data/teacher/
echo "samples: $(ls -d /data/teacher/*/p*_s*/ 2>/dev/null | wc -l)"

step "base 1.3B transformer"
BASE=$("$PY" -c "from huggingface_hub import snapshot_download as d; print(d('Wan-AI/Wan2.1-T2V-1.3B-Diffusers', allow_patterns=['transformer/*','model_index.json']))")
echo "BASE=$BASE"

step "train"
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_LOG_LEVEL=WARN
export WAN_DATA_ROOT=/data/teacher WAN_BASE_CKPT=$BASE WAN_DUMP_FOLDER=/runs/$RUN_ID WAN_EXPORT_DIR=/runs/$RUN_ID/diffusers_transformer
mkdir -p /runs/$RUN_ID
cd /tmp/tt
if [ "${MODE:-train}" = remat-cosine ]; then MODE=descent; DESCENT_ARGS="--remat-cosine ${DESCENT_EXTRA:-}"; fi
if [ "${MODE:-train}" = bf16-cosine ]; then MODE=descent; DESCENT_ARGS="--bf16-cosine ${DESCENT_EXTRA:-}"; fi
if [ "${MODE:-train}" = descent-tensor ]; then MODE=descent; DESCENT_ARGS="--per-tensor ${DESCENT_EXTRA:-}"; fi
if [ "${MODE:-train}" = descent ]; then   # gradient check on one core instead of training
  NEURON_RT_VISIBLE_CORES=0 PYTHONPATH=/tmp/tt "$PY" $REPO_DIR/checks/descent_check.py --data /data/teacher --base "$BASE" ${DESCENT_ARGS:-} 2>&1 | tee /runs/$RUN_ID/descent.log
  step "done"; exit 0
fi
if [ "${MODE:-train}" = sdpa ]; then   # Neuron SDPA vs exact math, with the NKI kernel on and off
  NEURON_RT_VISIBLE_CORES=0 "$PY" $REPO_DIR/checks/sdpa_precision.py 2>&1 | tee /runs/$RUN_ID/sdpa_nki_on.log
  NEURON_RT_VISIBLE_CORES=0 TORCH_NEURONX_ENABLE_NKI_SDPA=0 "$PY" $REPO_DIR/checks/sdpa_precision.py 2>&1 | tee /runs/$RUN_ID/sdpa_nki_off.log
  step "done"; exit 0
fi
if [ "${MODE:-train}" = opcheck ]; then   # backward of each output-head op against its closed form, one core
  NEURON_RT_VISIBLE_CORES=0 "$PY" $REPO_DIR/checks/op_check.py 2>&1 | tee /runs/$RUN_ID/opcheck.log
  step "done"; exit 0
fi
LOG_RANK=${LOG_RANK:-0} NGPU=${NGPU:-64} NNODES=${NNODES:-1} RDZV_ENDPOINT=${RDZV_ENDPOINT:-localhost:0} MODULE=torchtitan_neuron.recipes.wan21 CONFIG=wan21_t2v_flowmatch \
  ./run_train.sh 2>&1 | tee /runs/$RUN_ID/train.log
step "done"
