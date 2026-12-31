"""Write convergence.csv and convergence.svg from the three convergence runs (fixed-noise flow-matching loss)."""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [  # name, colour (categorical slots 1-3), training-video loss, held-out loss, by step
    ("One video, step size 3e-5", "#257de0",
     {1: .08093, 10: .08175, 20: .07729, 30: .07175, 40: .06903},
     {1: .09349, 10: .10321, 20: .11320, 30: .11502, 40: .12166}),
    ("One video, step size 1e-5", "#f47230",
     {1: .08117, 10: .07802, 20: .07632},
     {1: .09167, 10: .09533, 20: .09988}),
    ("Eight videos, step size 1e-5", "#00b894",
     {1: .09467, 10: .09398, 20: .09362, 30: .09277, 40: .09203, 50: .09105, 60: .09066, 70: .09002},
     {1: .08748, 10: .08751, 20: .08808, 30: .08804, 40: .08832, 50: .08838, 60: .08864, 70: .08894}),
]

with open(os.path.join(HERE, "convergence.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "step", "training_video_loss", "held_out_loss"])
    for name, _, tr, ho in RUNS:
        for s in tr:
            w.writerow([name, s, tr[s], ho[s]])

W, H = 1090, 460
PW, PH, TOP, LEFT, GAP = 400, 300, 70, 80, 110
X0, X1, Y0, Y1 = 0, 70, -16, 32  # percent change from step 1
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def panel(ox, title, idx):
    px = lambda s: ox + (s - X0) / (X1 - X0) * PW
    py = lambda v: TOP + (Y1 - v) / (Y1 - Y0) * PH
    out = [f'<text x="{ox}" y="{TOP - 22}" font-size="16" font-weight="600" fill="{TEXT}">{title}</text>']
    for v in range(-15, 31, 5):
        out.append(f'<line x1="{ox}" x2="{ox + PW}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{GRID if v else "#999999"}" stroke-width="1"/>')
        out.append(f'<text x="{ox - 8}" y="{py(v) + 4:.1f}" font-size="12" fill="{TEXT2}" text-anchor="end">{v:+d}%</text>')
    for s in range(0, 71, 10):
        out.append(f'<text x="{px(s):.1f}" y="{TOP + PH + 20}" font-size="12" fill="{TEXT2}" text-anchor="middle">{s}</text>')
    out.append(f'<text x="{ox + PW / 2}" y="{TOP + PH + 42}" font-size="13" fill="{TEXT2}" text-anchor="middle">training step</text>')
    for name, col, *series in RUNS:
        d = series[idx]
        base = d[1]
        pts = [(px(s), py(100 * (v / base - 1))) for s, v in d.items()]
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for x, y in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        last = list(d)[-1]
        out.append(f'<text x="{pts[-1][0] + 8:.1f}" y="{pts[-1][1] + 4:.1f}" font-size="12" fill="{TEXT}">{100 * (d[last] / base - 1):+.1f}%</text>')
    return out


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       f'<text x="{LEFT}" y="24" font-size="13" fill="{TEXT2}">Fixed-noise flow-matching loss, change from step 1. Wan2.1 1.3B student on one trn2.48xlarge.</text>']
svg += panel(LEFT, "Training videos: loss falls", 0)
svg += panel(LEFT + PW + GAP, "Held-out videos: loss rises (memorization)", 1)
lx = LEFT
for name, col, *_ in RUNS:  # legend
    svg.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{H - 18}" y2="{H - 18}" stroke="{col}" stroke-width="2"/>')
    svg.append(f'<circle cx="{lx + 11}" cy="{H - 18}" r="4" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
    svg.append(f'<text x="{lx + 30}" y="{H - 14}" font-size="13" fill="{TEXT}">{name}</text>')
    lx += 280
svg.append("</svg>")
open(os.path.join(HERE, "convergence.svg"), "w").write("\n".join(svg))
print("wrote convergence.csv and convergence.svg")
