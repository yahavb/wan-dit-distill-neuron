# Distilling a video DiT on AWS Trainium with TorchTitan, in native PyTorch

https://github.com/yahavb/wan-dit-distill-neuron/raw/main/docs/media/teaser.mp4

[Teaser video](docs/media/teaser.mp4): the same prompt and seed sent to three models served with SGLang on trn2. The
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

## Layout

- `attention/exact_attention.py`: the exact attention used in training.
- `checks/sdpa_precision.py`: the precision check.
- `docs/results/`: convergence numbers, scoring logs and the figure.
