import os
import json
import glob
import math
from pathlib import Path

ROOT = Path("/Users/darknight/.gemini/antigravity/scratch/jepa_flow_robotwin")
EVAL_DIR = ROOT / "results" / "eval_flagship10"
HIST_PATH = ROOT / "checkpoints" / "train_history.json"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

OFFICIAL = [
    ("DP (2D Diff)", 28.0, 0.6, "#64748b"),
    ("ACT (Chunk)", 29.7, 1.7, "#64748b"),
    ("DP3 (3D PCD)", 55.2, 5.0, "#64748b"),
    ("RDT-1B (VLA)", 34.5, 13.7, "#3b82f6"),
    ("pi0 (3B VLA)", 46.4, 16.3, "#8b5cf6"),
]

# 1. Aggregate all 10 tasks x 2 configs = 200 live episodes
tasks_data = {}
for rj in sorted(glob.glob(str(EVAL_DIR / "*" / "*" / "result.json"))):
    d = json.load(open(rj))
    eps = d.get("episodes", [])
    pass_steps = [e["steps"] for e in eps if e.get("success")]
    tasks_data.setdefault(d["task"], {})[d["config"]] = {
        "successes": d["successes"],
        "trials": d["trials"],
        "sr": d["success_rate"],
        "elapsed_min": d["elapsed_min"],
        "min_pass_steps": min(pass_steps) if pass_steps else None,
        "mean_pass_steps": round(sum(pass_steps) / len(pass_steps), 1) if pass_steps else None,
    }

ordered_tasks = sorted(
    tasks_data.keys(),
    key=lambda t: (-tasks_data[t]["demo_clean"]["sr"], -tasks_data[t]["demo_randomized"]["sr"], t),
)

easy_mean = sum(tasks_data[t]["demo_clean"]["sr"] for t in ordered_tasks) / len(ordered_tasks)
hard_mean = sum(tasks_data[t]["demo_randomized"]["sr"] for t in ordered_tasks) / len(ordered_tasks)
easy_tot = sum(tasks_data[t]["demo_clean"]["successes"] for t in ordered_tasks)
hard_tot = sum(tasks_data[t]["demo_randomized"]["successes"] for t in ordered_tasks)

summary = {
    "model": "JEPA-Flow-50 (V-JEPA2-L 304M frozen + Flan-T5-base 110M frozen + 12L DiT-Flow+FLARE 93.1M trainable)",
    "total_params_m": 507.1,
    "trainable_params_m": 93.11,
    "training_data": "RoboTwin 2.0 LeRobot v2.1 (all 50 tasks x 50 demo_clean = 2,500 demos, 548,893 frames, 0 pixel aug)",
    "training_steps": 40000,
    "tasks_evaluated": len(ordered_tasks),
    "trials_per_task_per_setting": 10,
    "total_live_rollouts": len(ordered_tasks) * 20,
    "easy_mean_sr": round(easy_mean, 2),
    "easy_total_pass": easy_tot,
    "hard_mean_sr": round(hard_mean, 2),
    "hard_total_pass": hard_tot,
    "per_task": {t: tasks_data[t] for t in ordered_tasks},
}
with open(ROOT / "results" / "final_10task_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# 2. Generate SVG 1: Per-task Easy vs Hard + Official Leaderboard Comparison
W, H = 1180, 520
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
    '<style>',
    '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
    '  .title { font-size: 18px; font-weight: 700; fill: #0f172a; }',
    '  .sub { font-size: 12px; fill: #475569; }',
    '  .lbl { font-size: 12px; fill: #1e293b; font-weight: 500; }',
    '  .val { font-size: 11px; fill: #0f172a; font-weight: 600; }',
    '  .axis { font-size: 11px; fill: #64748b; }',
    '</style>',
    f'<rect width="{W}" height="{H}" fill="#ffffff" rx="10"/>',
    '<text x="28" y="34" class="title">JEPA-Flow-50 on RoboTwin 2.0 (10 Flagship Bimanual Tasks, 200 Live SAPIEN Rollouts)</text>',
    '<text x="28" y="54" class="sub">Single unified 50-task checkpoint (93.1M trainable, frozen V-JEPA 2 ViT-L, ZERO pixel augmentation) vs. published 50-task official baselines</text>',
]

# Left panel: Per-task horizontal grouped bars
lx0, ly0, lw = 185, 92, 360
svg.append('<text x="28" y="80" class="lbl" style="font-size:13px;font-weight:700;">A. Per-Task Success Rate (10 trials each)</text>')
# Grid lines
for pct in [0, 25, 50, 75, 100]:
    gx = lx0 + lw * pct / 100.0
    svg.append(f'<line x1="{gx:.1f}" y1="{ly0}" x2="{gx:.1f}" y2="{ly0 + 365}" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(f'<text x="{gx:.1f}" y="{ly0 + 382}" text-anchor="middle" class="axis">{pct}%</text>')

for i, t in enumerate(ordered_tasks):
    y = ly0 + 8 + i * 36
    esr = tasks_data[t]["demo_clean"]["sr"]
    hsr = tasks_data[t]["demo_randomized"]["sr"]
    svg.append(f'<text x="{lx0 - 10}" y="{y + 16}" text-anchor="end" class="lbl">{t}</text>')
    ew = max(2.0, lw * esr / 100.0) if esr > 0 else 2.0
    hw = max(2.0, lw * hsr / 100.0) if hsr > 0 else 2.0
    svg.append(f'<rect x="{lx0}" y="{y}" width="{ew:.1f}" height="12" rx="3" fill="#0ea5e9"/>')
    svg.append(f'<text x="{lx0 + ew + 5:.1f}" y="{y + 10}" class="val">{esr:.0f}%</text>')
    svg.append(f'<rect x="{lx0}" y="{y + 14}" width="{hw:.1f}" height="12" rx="3" fill="#f97316"/>')
    if hsr > 0:
        svg.append(f'<text x="{lx0 + hw + 5:.1f}" y="{y + 24}" class="val" style="fill:#c2410c;">{hsr:.0f}%</text>')
    else:
        svg.append(f'<text x="{lx0 + 6:.1f}" y="{y + 24}" class="axis">0%</text>')

# Legend left
svg.append('<rect x="330" y="68" width="12" height="10" rx="2" fill="#0ea5e9"/><text x="346" y="77" class="axis">Easy (demo_clean)</text>')
svg.append('<rect x="455" y="68" width="12" height="10" rx="2" fill="#f97316"/><text x="471" y="77" class="axis">Hard (5-axis DR)</text>')

# Right panel: Headline comparison vs official baselines
rx0, ry0, rw, rh = 640, 100, 505, 310
svg.append('<text x="640" y="80" class="lbl" style="font-size:13px;font-weight:700;">B. Headline Comparison vs. Official Leaderboard</text>')
for pct in [0, 20, 40, 60]:
    gy = ry0 + rh - rh * pct / 65.0
    svg.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0 + rw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(f'<text x="{rx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

models_cmp = OFFICIAL + [("JEPA-Flow-50\n(Ours, 10t)", easy_mean, hard_mean, "#10b981")]
col_w = rw / len(models_cmp)
for i, (name, ev, hv, col) in enumerate(models_cmp):
    cx = rx0 + i * col_w + col_w * 0.5
    bw = 26
    eh = rh * ev / 65.0
    hh = rh * hv / 65.0
    is_ours = (i == len(models_cmp) - 1)
    ec = "#0284c7" if is_ours else "#94a3b8"
    hc = "#ea580c" if is_ours else "#cbd5e1"
    if is_ours:
        svg.append(f'<rect x="{cx - bw - 8:.1f}" y="{ry0 - 6}" width="{bw*2 + 16}" height="{rh + 12}" rx="6" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5"/>')
    svg.append(f'<rect x="{cx - bw - 2:.1f}" y="{ry0 + rh - eh:.1f}" width="{bw}" height="{eh:.1f}" rx="3" fill="{ec}"/>')
    svg.append(f'<text x="{cx - bw/2 - 2:.1f}" y="{ry0 + rh - eh - 5:.1f}" text-anchor="middle" class="val">{ev:.1f}%</text>')
    svg.append(f'<rect x="{cx + 2:.1f}" y="{ry0 + rh - hh:.1f}" width="{bw}" height="{max(hh, 2):.1f}" rx="3" fill="{hc}"/>')
    svg.append(f'<text x="{cx + bw/2 + 2:.1f}" y="{ry0 + rh - hh - 5:.1f}" text-anchor="middle" class="val" style="fill:{"#c2410c" if is_ours else "#334155"};">{hv:.1f}%</text>')
    for j, ln in enumerate(name.split("\n")):
        svg.append(f'<text x="{cx:.1f}" y="{ry0 + rh + 18 + j*14}" text-anchor="middle" class="lbl" style="font-size:11px;{"font-weight:700;fill:#065f46;" if is_ours else ""}">{ln}</text>')

svg.append(f'<text x="{rx0}" y="{H - 18}" class="axis">Note: Official DP/ACT/DP3/RDT/pi0 numbers are 50-task x 100-trial means; JEPA-Flow-50 is 10 flagship tasks x 10 trials (200 rollouts).</text>')
svg.append('</svg>')
(ASSETS / "01_benchmark_leaderboard.svg").write_text("\n".join(svg))

# 3. Generate SVG 2: Training Convergence (flow_mse log + flare_cos)
hist = json.load(open(HIST_PATH))
W2, H2 = 1040, 380
s2 = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}" width="{W2}" height="{H2}">',
    '<style>',
    '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
    '  .title { font-size: 17px; font-weight: 700; fill: #0f172a; }',
    '  .sub { font-size: 12px; fill: #475569; }',
    '  .axis { font-size: 11px; fill: #64748b; }',
    '  .lbl { font-size: 12px; font-weight: 700; fill: #1e293b; }',
    '</style>',
    f'<rect width="{W2}" height="{H2}" fill="#ffffff" rx="10"/>',
    '<text x="28" y="32" class="title">JEPA-Flow-50 Training Dynamics (40,000 Steps, All 50 Tasks, 548,893 Frames, 73 min on 1x A100)</text>',
    '<text x="28" y="50" class="sub">Batch=256 (10.24M samples), BF16 + TF32 + torch.compile, 1D-RoPE + 10% Language CFG + FLARE future-latent alignment</text>',
]

def plot_panel(x0, y0, pw, ph, title, ys, y_min, y_max, log_scale, color, ticks, fmt):
    s2.append(f'<text x="{x0}" y="{y0 - 10}" class="lbl">{title}</text>')
    s2.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" rx="4"/>')
    for tv in ticks:
        if log_scale:
            frac = (math.log10(tv) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))
        else:
            frac = (tv - y_min) / (y_max - y_min)
        gy = y0 + ph - frac * ph
        s2.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        s2.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{fmt(tv)}</text>')
    for st in [0, 10000, 20000, 30000, 40000]:
        gx = x0 + pw * st / 40000.0
        s2.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0 + ph}" stroke="#e2e8f0"/>')
        s2.append(f'<text x="{gx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" class="axis">{st//1000}k</text>')
    pts = []
    for rec, yv in zip(hist, ys):
        px = x0 + pw * rec["step"] / 40000.0
        yc = min(max(yv, y_min), y_max)
        if log_scale:
            frac = (math.log10(yc) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))
        else:
            frac = (yc - y_min) / (y_max - y_min)
        py = y0 + ph - frac * ph
        pts.append(f"{px:.1f},{py:.1f}")
    s2.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>')
    # Annotate start & end
    s2.append(f'<text x="{x0 + pw - 6}" y="{y0 + 18}" text-anchor="end" class="lbl" style="fill:{color};">Final @ 40k: {fmt(ys[-1])}</text>')

plot_panel(70, 88, 420, 240, "Rectified Flow Matching MSE (log scale)", [r["flow_mse"] for r in hist], 0.0005, 2.0, True, "#0284c7", [0.001, 0.01, 0.1, 1.0], lambda v: f"{v:.4f}" if v < 0.01 else f"{v:.2f}")
plot_panel(580, 88, 420, 240, "FLARE Future V-JEPA Cosine Similarity (t+8)", [r["flare_cos"] for r in hist], 0.50, 1.00, False, "#059669", [0.5, 0.7, 0.85, 0.95, 1.0], lambda v: f"{v:.4f}")
s2.append('</svg>')
(ASSETS / "02_training_convergence.svg").write_text("\n".join(s2))

print(f"CHARTS_OK | Easy={easy_mean:.2f}% ({easy_tot}/100) | Hard={hard_mean:.2f}% ({hard_tot}/100)")
