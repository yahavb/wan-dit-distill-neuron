"""Demo web app: pick a gravity prompt, press Generate, and the same prompt and seed go to three Wan2.1 servers on
trn2 at once: the original 1.3B student, the distilled 1.3B student, and the 14B teacher.

python3 demo/app.py            # then open http://127.0.0.1:8765

Each server is SGLang Diffusion with the sglang-neuron plugin (OpenAI videos API) on a trn2 pod, listening on the
ClusterIP Service (k8s/*-deploy.yaml). The app reaches each one through kubectl port-forward, which binds
127.0.0.1 on this machine:
    kubectl port-forward svc/wan-distill-serve-wan21-1p3b 30001:30000            # 1.3B original, 8 chips
    kubectl port-forward svc/wan-distill-serve-wan21-1p3b-distilled 30002:30000  # 1.3B distilled, 8 chips
    kubectl port-forward svc/wan-distill-serve-wan21-14b 30003:30000             # 14B teacher, 16 chips
The app itself listens on 127.0.0.1 only. Stdlib only.
"""
import json
import os
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "videos", "live")
HOST = os.environ.get("DEMO_HOST", "127.0.0.1")
PORT = int(os.environ.get("DEMO_PORT", "8765"))
PROMPT_DIR = os.path.join(HERE, "..", "data", "prompts")

MODELS = [
    {"key": "base", "label": "Student: Wan2.1 1.3B, original", "steps": 50, "guidance": 5.0, "chips": 8,
     "size": "1.3 billion parameters, 2.6 GB of transformer weights",
     "server": os.environ.get("SERVER_BASE", "http://127.0.0.1:30001"),
     "missing": "The original 1.3B server is not reachable. Start its port-forward on 30001."},
    {"key": "distilled", "label": "Student: Wan2.1 1.3B, distilled from the 14B", "steps": 50, "guidance": 5.0, "chips": 8,
     "size": "1.3 billion parameters, 2.6 GB of transformer weights",
     "server": os.environ.get("SERVER_DISTILLED", "http://127.0.0.1:30002"),
     "missing": "Not trained yet. This column fills in once the distilled student is served."},
    {"key": "teacher", "label": "Teacher: Wan2.1 14B", "steps": 50, "guidance": 5.0, "chips": 16,
     "size": "14 billion parameters, 28 GB of transformer weights",
     "server": os.environ.get("SERVER_TEACHER", "http://127.0.0.1:30003"),
     "missing": "The 14B server is not reachable. Start its port-forward on 30003."},
]

# The three gravity prompts (Kinetics-400 captions): the same ones the teacher data and training use.
_grav = [l.strip() for l in open(os.path.join(PROMPT_DIR, "gravity3.txt")) if l.strip()]
PROMPTS = [
    ("Tea poured from a kettle", _grav[0]),
    ("Basketball dribbled on a court", _grav[1]),
    ("Pancake tossed and caught", _grav[2]),
]
NEGATIVE = open(os.path.join(PROMPT_DIR, "negative.txt")).read().strip()
JOBS = {}


def server_up(url):
    try:
        urllib.request.urlopen(url + "/health", timeout=2)
        return True
    except Exception:
        return False


def generate(job_id, model, prompt, seed):
    job = JOBS[job_id]
    t0 = time.time()
    try:
        body = json.dumps({"prompt": prompt, "negative_prompt": NEGATIVE, "size": "832x480", "num_frames": 81,
                           "fps": 16, "num_inference_steps": model["steps"], "guidance_scale": model["guidance"],
                           "seed": seed}).encode()
        req = urllib.request.Request(model["server"] + "/v1/videos", data=body,
                                     headers={"Content-Type": "application/json"})
        vid = json.load(urllib.request.urlopen(req, timeout=60))["id"]
        while True:
            st = json.load(urllib.request.urlopen(f'{model["server"]}/v1/videos/{vid}', timeout=60))
            job["text"] = f"Generating on trn2: {time.time() - t0:.0f} seconds so far."
            if st.get("status") == "completed":
                break
            if st.get("status") in ("failed", "cancelled"):
                raise RuntimeError(f'the server says {st.get("status")}: {st.get("error")}')
            time.sleep(1)
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, f"{job_id}.mp4")
        with urllib.request.urlopen(f'{model["server"]}/v1/videos/{vid}/content', timeout=300) as r, \
                open(path, "wb") as f:
            f.write(r.read())
        dt = time.time() - t0
        job.update(state="done", url=f"/live/{job_id}.mp4",
                   text=f"Done in {dt:.0f} seconds on trn2, {model['steps']} denoising steps. "
                        f"Cost: {model['chips'] * dt / 3600:.2f} chip-hours per video, "
                        f"{3600 / dt:.0f} videos per node-hour.")
    except Exception as e:
        job.update(state="error", text=f"Generation failed after {time.time() - t0:.0f} seconds: {e}")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Teaching gravity on Trainium</title>
<style>
 body{font:20px/1.5 system-ui,sans-serif;background:#000;color:#fff;margin:24px}
 h1{font-size:32px} label,select,button,input{font-size:22px}
 select,button,input{background:#111;color:#fff;border:2px solid #fff;border-radius:6px;padding:8px}
 button:focus,select:focus,input:focus,video:focus{outline:4px solid #ffd400}
 button:disabled{opacity:.5}
 .row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-end} .col{flex:1;min-width:300px}
 .col h2{font-size:24px;margin:8px 0} video{width:100%;background:#222;min-height:120px}
 .desc{font-size:20px} .res{font-size:18px;color:#ddd;margin:0 0 8px} .prompt{font-size:18px;color:#ddd;max-width:1200px}
</style></head><body>
<h1>Teaching gravity on Trainium: a 14B teacher, a 1.3B student</h1>
<div class="row">
 <div><label for="prompt">Prompt</label><br><select id="prompt"></select></div>
 <div><label for="seed">Seed</label><br><input id="seed" type="number" value="0" min="0" style="width:7em"></div>
 <div><button id="gen">Generate</button></div>
</div>
<p class="prompt" id="ptext"></p>
<div class="row" id="cols"></div>
<p id="status" role="status" aria-live="polite"></p>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
DATA.prompts.forEach((p,i)=>{const o=document.createElement('option');o.value=i;o.text=p[0];$('prompt').add(o)});
DATA.models.forEach(m=>{
  const c=document.createElement('section');c.className='col';c.setAttribute('aria-label',m.label);
  c.innerHTML=`<h2>${m.label}</h2><p class="res">${m.res}</p><video id="v-${m.key}" controls loop muted playsinline hidden></video><p class="desc" id="d-${m.key}" aria-live="polite"></p>`;
  $('cols').appendChild(c)});
const showPrompt=()=>{$('ptext').textContent='Prompt: '+DATA.prompts[$('prompt').value][1]};
$('prompt').onchange=showPrompt; showPrompt();
$('gen').onclick=async()=>{
  $('gen').disabled=true; $('status').textContent='Sent to all three models on trn2.';
  DATA.models.forEach(m=>{const v=$('v-'+m.key);v.hidden=true;v.removeAttribute('src');$('d-'+m.key).textContent=''});
  const r=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt:+$('prompt').value,seed:+$('seed').value})});
  const jobs=await r.json();
  const poll=async()=>{let busy=false;
    for(const [key,id] of Object.entries(jobs)){
      const j=await (await fetch('/job/'+id)).json(); $('d-'+key).textContent=j.text;
      if(j.state==='done'){const v=$('v-'+key);if(!v.src.endsWith(j.url)){v.src=j.url;v.hidden=false;v.play()}}
      if(j.state==='running')busy=true}
    if(busy)setTimeout(poll,2000);else{$('gen').disabled=false;$('status').textContent='Finished.'}};
  poll()};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            data = {"models": [{"key": m["key"], "label": m["label"],
                                "res": f'{m["size"]}. Served on a trn2.48xlarge: {m["chips"]} Trainium2 chips' + (" (half the instance)." if m["chips"] == 8 else " (the whole instance).")}
                               for m in MODELS], "prompts": PROMPTS}
            return self.send(200, PAGE.replace("__DATA__", json.dumps(data)), "text/html; charset=utf-8")
        if self.path.startswith("/job/"):
            return self.send(200, json.dumps(JOBS.get(self.path[5:], {"state": "error", "text": "unknown job"})))
        if self.path.startswith("/live/"):
            name = os.path.basename(self.path[len("/live/"):].split("?")[0])
            full = os.path.join(OUT, name)
            if not name.endswith(".mp4") or not os.path.isfile(full):
                return self.send(404, "not found", "text/plain")
            with open(full, "rb") as f:
                return self.send(200, f.read(), "video/mp4")
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/generate":
            return self.send(404, "not found", "text/plain")
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        prompt, seed = PROMPTS[int(req["prompt"])][1], int(req["seed"])
        jobs = {}
        for m in MODELS:
            jid = uuid.uuid4().hex
            if server_up(m["server"]):
                JOBS[jid] = {"state": "running", "text": "Generating on trn2."}
                threading.Thread(target=generate, args=(jid, m, prompt, seed), daemon=True).start()
            else:
                JOBS[jid] = {"state": "error", "text": m["missing"]}
            jobs[m["key"]] = jid
        self.send(200, json.dumps(jobs))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"open http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
