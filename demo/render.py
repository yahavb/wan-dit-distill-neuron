"""Render the three training prompts at the given seeds on one live server (the demo app's request), for side by side
comparison. python3 demo/render.py --server http://127.0.0.1:30001 --name base --seeds 0,22,44 --out demo/videos/compare"""
import argparse, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))
from app import NEGATIVE, PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--seeds", default="0,22,44"); ap.add_argument("--out", default="demo/videos/compare")
ap.add_argument("--steps", type=int, default=50); ap.add_argument("--guidance", type=float, default=5.0)
a = ap.parse_args()
for pi, (label, prompt) in enumerate(PROMPTS):
    for seed in [int(s) for s in a.seeds.split(",") if s]:
        path = os.path.join(a.out, a.name, f"p{pi}_s{seed}.mp4")
        if os.path.exists(path):
            continue
        t0 = time.time()
        body = json.dumps({"prompt": prompt, "negative_prompt": NEGATIVE, "size": "832x480", "num_frames": 81, "fps": 16,
                           "num_inference_steps": a.steps, "guidance_scale": a.guidance, "seed": seed}).encode()
        vid = json.load(urllib.request.urlopen(urllib.request.Request(a.server + "/v1/videos", data=body,
                        headers={"Content-Type": "application/json"}), timeout=60))["id"]
        while (st := json.load(urllib.request.urlopen(f"{a.server}/v1/videos/{vid}", timeout=60))).get("status") != "completed":
            if st.get("status") in ("failed", "cancelled"):
                sys.exit(f"{label} seed {seed}: {st}")
            time.sleep(2)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(f"{a.server}/v1/videos/{vid}/content", timeout=300) as r, open(path, "wb") as f:
            f.write(r.read())
        print(f"{a.name} {label} seed {seed}: {time.time() - t0:.0f} s", flush=True)
