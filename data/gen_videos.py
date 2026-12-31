"""Generate videos for a list of prompts and seeds with one Wan checkpoint on SGLang Diffusion (Neuron).

python3 gen_videos.py --model DIR --name NAME --prompts prompts/gravity3.txt --negative negative.txt \
    --seeds 0,1 --steps 50 --guidance 5.0 --out /cache/wan/videos

The model loads once (64 workers, TP x CFG2 x CP); every (prompt, seed) is one request. Each video is saved
as <out>/<name>/p<prompt index>_s<seed>/frames.npy (uint8 [F, H, W, 3]) plus video.mp4, and one JSON line
per video goes to <out>/<name>/index.jsonl with the settings and the wall time.
"""
import argparse
import json
import os
import time

import numpy as np


def save_mp4(frames, path, fps=16):
    try:
        import imageio.v3 as iio
        iio.imwrite(path, frames, fps=fps, codec="libx264")
        return True
    except Exception as e:  # the frames.npy is the artifact the scores read; the mp4 is for viewing
        print(f"mp4 not written ({type(e).__name__}: {e})", flush=True)
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--negative", required=True)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--save-latents", action="store_true",
                   help="also keep the model's final latents and text embeddings per video (latents.pt, embeds.pt),"
                        " as distillation data; needs plugin_save_for_training.patch")
    p.add_argument("--no-frames", action="store_true", help="skip frames.npy (keep the mp4)")
    a = p.parse_args()
    if a.save_latents:
        os.environ["SGLANG_NEURON_SAVE_FOR_TRAINING"] = os.path.join(a.out, a.name, ".staging")

    from sglang.multimodal_gen import DiffGenerator

    prompts = [l.strip() for l in open(a.prompts) if l.strip()]
    negative = open(a.negative).read().strip()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    gen = DiffGenerator.from_pretrained(model_path=a.model, num_gpus=64, tp_size=a.tp, cfg_parallel_degree=2)
    print(f"LOADED {a.name} in {time.time() - t0:.0f} s", flush=True)

    with open(os.path.join(out, "index.jsonl"), "a") as idx:
        for pi, prompt in enumerate(prompts):
            for seed in seeds:
                d = os.path.join(out, f"p{pi}_s{seed}")
                if os.path.exists(os.path.join(d, "video.mp4")):
                    print(f"SKIP {a.name} p{pi} s{seed}: already made", flush=True)
                    continue
                os.makedirs(d, exist_ok=True)
                t = time.time()
                res = gen.generate(sampling_params_kwargs=dict(
                    prompt=prompt, negative_prompt=negative, height=480, width=832, num_frames=81,
                    num_inference_steps=a.steps, guidance_scale=a.guidance, seed=seed, save_output=False))
                frames = np.stack([np.asarray(f) for f in res.frames]).astype(np.uint8)
                dt = time.time() - t
                if not a.no_frames:
                    np.save(os.path.join(d, "frames.npy"), frames)
                if a.save_latents:
                    st = os.environ["SGLANG_NEURON_SAVE_FOR_TRAINING"]
                    for f in ("latents.pt", "embeds.pt"):
                        os.replace(os.path.join(st, f), os.path.join(d, f))
                mp4 = save_mp4(frames, os.path.join(d, "video.mp4"))
                rec = dict(model=a.name, model_path=a.model, prompt_index=pi, prompt=prompt, seed=seed,
                           steps=a.steps, guidance=a.guidance, negative_prompt=negative, shape=list(frames.shape),
                           seconds=round(dt, 1), mp4=mp4)
                idx.write(json.dumps(rec, ensure_ascii=False) + "\n")
                idx.flush()
                print(f"VIDEO {a.name} p{pi} s{seed} {list(frames.shape)} in {dt:.0f} s", flush=True)
    gen.shutdown()
    print(f"DONE {a.name} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":  # SGLang starts the workers as subprocesses
    main()
