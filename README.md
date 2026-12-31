# Distilling a video DiT on AWS Trainium with TorchTitan, in native PyTorch

![Teaser: three models, same prompt, on trn2](docs/media/teaser.gif)

[Full-quality video](docs/media/teaser.mp4): the same prompt and seed sent to three models served with SGLang on trn2. The
waits are shown 6 times faster.

This repo shows a video diffusion transformer (DiT) distilled on AWS Trainium (trn2) with TorchTitan and
torch-neuronx: plain PyTorch modules, FSDP2, activation recompute, no custom training framework. The teacher is
Wan2.1-T2V-14B and the student is Wan2.1-T2V-1.3B. The student is fine-tuned with flow matching on videos the teacher
generated for three gravity scenes: tea poured from a kettle, a basketball dribble, a pancake toss.

## What it shows

- **The stack trains a 1.3B DiT end to end on one trn2.48xlarge**: 64 ranks, FSDP2, bf16 compute with fp32 gradient
  reduction, full attention over 32,760 video tokens per sample in 1024-query chunks.
- **The training converges on a quick memorization test.** This is a deliberately small check, sized for fast
  iteration (hours, not days), that the stack trains correctly; it is not the full distillation run. Fixed-noise
  flow-matching loss on the training video when the student memorizes one tea video: 0.0809, 0.0818, 0.0773, 0.0718, 0.0690 at steps 1, 10, 20, 30, 40, while the loss on held-out videos rises
  from 0.0935 to 0.1217. With 8 videos the training loss falls steadily, 4% in 60 steps.

![Convergence on trn2](docs/results/convergence.svg)

The numbers behind the figure are in `docs/results/convergence.csv`, the scoring logs per noise level are next to it,
and `docs/results/make_figure.py` redraws it.

- **The gradient is correct**, checked on Neuron by central differences on the real model, and the bf16 training
  gradient agrees with the fp32 one (cosine 0.99).

## Serving cost: the student against the teacher

All three models are served with SGLang Diffusion on one trn2.48xlarge (16 Trainium2 chips), 832x480, 81 frames,
50 denoising steps, timed warm.

- The 1.3B student on 8 chips makes a video in about 21 seconds: 168 chip-seconds.
- The 14B teacher on 16 chips makes a video in about 41 seconds: 656 chip-seconds.
- So the student is about 2x faster and uses about 3.9x less compute per video.

The distilled student in the demo was trained before the attention fix below; a full run on the fixed code is next.

## A precision issue we found, and the workaround

`F.scaled_dot_product_attention` on torch-neuronx runs an NKI flash kernel when the query length divides by 128 and
there is no mask. That kernel computes in reduced precision even for float32 inputs. Once attention is sharp, its
gradients are up to 9% off. Over 30 blocks the error compounded until most weight updates were only about 30% aligned
with the true gradient, and the loss did not go down.

- `checks/sdpa_precision.py` reproduces it on one NeuronCore, with the kernel on and off
  (`TORCH_NEURONX_ENABLE_NKI_SDPA=0`).
- `attention/exact_attention.py` is the workaround used for every result above: matmul, float32 softmax, matmul, and
  a closed-form backward, chunked over queries so the scores of one chunk exist at a time.

LLM training with a document mask is not affected: a mask sends the op to the exact path.

## Run it end to end

You need an EKS cluster with trn2.48xlarge nodes, the Neuron DRA driver, and a Hugging Face token. Everything runs on
SGLang Diffusion (with the sglang-neuron plugin) or TorchTitan on Neuron; nothing runs on CPU.

1. Create the secret and the chip claims: `kubectl create secret generic hf-token --from-literal=HF_TOKEN=...`, then
   `kubectl apply -f k8s/neuron-claims.yaml`. Add a `github-token` secret only if this repo or your TorchTitan fork is
   private.
2. Pick one node for the data, training and distilled server (they share its disk):
   `kubectl label node <node> wan-distill/data=true`.
3. Make the teacher data: `kubectl apply -f k8s/teacher-data-job.yaml`. The 14B renders 3 prompts x 64 seeds on 16
   chips, about 41 s each.
4. Train the student: `kubectl apply -f k8s/train-job.yaml`. It runs 200 steps at learning rate 1e-5 and checks the
   validation loss every 50 steps.
5. Serve the three models: `kubectl apply -f k8s/base-deploy.yaml -f k8s/distilled-deploy.yaml -f k8s/teacher-deploy.yaml`.
   Each is a Deployment plus a ClusterIP Service, reachable only from inside the cluster.
6. Run the demo on your machine:
   `kubectl port-forward svc/wan-distill-serve-wan21-1p3b 30001:30000`, the same for `-distilled` on 30002 and
   `wan21-14b` on 30003, then `python3 demo/app.py` and open http://127.0.0.1:8765.

The training job needs a TorchTitan Neuron fork with the recipes API (`TT_REPO` in `k8s/train-job.yaml`). The Wan2.1
model and recipe in `torchtitan/` are copied into it at start.

## Layout

- `k8s/`: the teacher data job, the training job, the three serving Deployments with their Services, the chip claims.
- `data/`: teacher video generation on SGLang (`gen_job.sh`, `gen_videos.py`) and the prompts.
- `train/train_job.sh`: what the training pod runs; also the gradient and precision checks (`MODE`).
- `serve/serve_job.sh`: what each serving pod runs.
- `torchtitan/`: the Wan2.1 model, flow-matching trainer, validator and recipe for TorchTitan, with unit tests.
- `patches/`: the sglang-neuron patches (admit Wan2.1, save teacher latents) and one TorchTitan checkpoint fix.
- `demo/`: the three-column web app and a side-by-side render script.
- `attention/exact_attention.py`: the exact attention used in training.
- `checks/`: the SDPA precision check, per-op gradient checks and the finite-difference descent check.
- `docs/results/`: convergence numbers, scoring logs and the figure.
