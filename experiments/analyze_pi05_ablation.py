#!/usr/bin/env python3
"""分析 2026-12-05 pi0.5 四臂消融的真实 metrics，生成论文图表与统计表。"""
import json, math, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
METRICS = ROOT / "results" / "pi05_rerun_20261205_metrics.jsonl"
OUT = ROOT / "results"

ARMS = {
    "train_A_ki.log":   ("A_ki",   "Knowledge Insulation + QUANTILES + Beta(1.5,1.0)"),
    "train_B_lm.log":   ("B_lm",   "Unfreeze VLM LM (freeze vision)"),
    "train_C_mstd.log": ("C_mstd", "QUANTILES -> MEAN_STD"),
    "train_D_beta.log": ("D_beta", "Beta(1.5,1.0) -> Uniform timestep"),
}

rows = []
for line in METRICS.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("log") in ARMS and r.get("last_loss") is not None:
        rows.append(r)

by_arm = defaultdict(list)
for r in rows:
    by_arm[ARMS[r["log"]][0]].append(r)

print("=" * 78)
print("pi0.5 four-arm ablation — REAL data from 2026-12-05 rerun")
print("=" * 78)
print(f"{'Arm':<8} {'N':>4} {'steps':>6} {'first':>7} {'last':>7} {'min':>7} {'mean':>7} {'std':>7}")
stats = {}
for arm, _ in ARMS.values():
    pts = sorted(by_arm[arm], key=lambda x: x.get("steps") or 0)
    losses = [p["last_loss"] for p in pts]
    steps = max((p.get("steps") or 0) for p in pts)
    mean = statistics.mean(losses)
    sd = statistics.pstdev(losses) if len(losses) > 1 else 0.0
    stats[arm] = dict(n=len(pts), steps=steps, first=losses[0], last=losses[-1],
                      min=min(losses), mean=mean, sd=sd)
    print(f"{arm:<8} {len(pts):>4} {steps:>6} {losses[0]:>7.4f} {losses[-1]:>7.4f} "
          f"{min(losses):>7.4f} {mean:>7.4f} {sd:>7.4f}")

# 表格（Markdown，论文 Appendix 用）
tbl = ["| Arm | Samples | Steps | First loss | Last loss | Min loss | Mean ± SD |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for arm, s in stats.items():
    tbl.append(f"| {arm} | {s['n']} | {s['steps']} | {s['first']:.4f} | {s['last']:.4f} | "
               f"{s['min']:.4f} | {s['mean']:.4f} ± {s['sd']:.4f} |")
(OUT / "pi05_ablation_statistics.md").write_text("\n".join(tbl) + "\n", encoding="utf-8")
print("\nSaved:", OUT / "pi05_ablation_statistics.md")

# SVG loss 曲线（纯 Python，不依赖 matplotlib）
def make_svg():
    W, H = 900, 460
    pad_l, pad_r, pad_t, pad_b = 70, 200, 30, 55
    colors = {"A_ki": "#2563eb", "B_lm": "#dc2626", "C_mstd": "#16a34a", "D_beta": "#9333ea"}
    all_x = [p.get("steps") or 0 for pts in by_arm.values() for p in pts]
    all_y = [p["last_loss"] for pts in by_arm.values() for p in pts]
    xmax = max(all_x) or 1
    ymin, ymax = max(0, min(all_y) - 0.05), max(all_y) + 0.05
    def X(v): return pad_l + (v / xmax) * (W - pad_l - pad_r)
    def Y(v): return H - pad_b - ((v - ymin) / (ymax - ymin)) * (H - pad_t - pad_b)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="450" y="22" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">pi0.5 four-arm fine-tuning loss (2026-12-05, DGX Spark GB10)</text>']
    # grid
    for i in range(6):
        y = ymin + (ymax - ymin) * i / 5
        yy = Y(y)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W-pad_r}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{y:.2f}</text>')
    for i in range(6):
        x = xmax * i / 5
        xx = X(x)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H-pad_b}" stroke="#f3f4f6" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{H-pad_b+18}" text-anchor="middle" font-size="11" fill="#6b7280">{int(x)}</text>')
    parts.append(f'<text x="{(W-pad_r+pad_l)/2:.0f}" y="{H-12}" text-anchor="middle" font-size="12" fill="#374151">Training steps</text>')
    parts.append(f'<text x="16" y="{(H-pad_b+pad_t)/2:.0f}" text-anchor="middle" font-size="12" fill="#374151" transform="rotate(-90 16 {(H-pad_b+pad_t)/2:.0f})">Loss</text>')
    for arm, _ in ARMS.values():
        pts = sorted(by_arm[arm], key=lambda x: x.get("steps") or 0)
        if not pts: continue
        coords = " ".join(f"{X(p.get('steps') or 0):.1f},{Y(p['last_loss']):.1f}" for p in pts)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{colors[arm]}" stroke-width="2" stroke-linejoin="round"/>')
        for p in pts[::max(1, len(pts)//12)]:
            parts.append(f'<circle cx="{X(p.get("steps") or 0):.1f}" cy="{Y(p["last_loss"]):.1f}" r="2.5" fill="{colors[arm]}"/>')
    for i, (arm, label) in enumerate(ARMS.values()):
        s = stats[arm]
        yy = pad_t + 14 + i * 24
        parts.append(f'<line x1="{W-pad_r+12}" y1="{yy-5}" x2="{W-pad_r+38}" y2="{yy-5}" stroke="{colors[arm]}" stroke-width="3"/>')
        parts.append(f'<text x="{W-pad_r+44}" y="{yy}" font-size="11" fill="#111827">{arm}: {s["last"]:.3f} ({s["steps"]} steps)</text>')
    parts.append('</svg>')
    return "\n".join(parts)

svg = make_svg()
(OUT / "pi05_ablation_loss_curves.svg").write_text(svg, encoding="utf-8")
print("Saved:", OUT / "pi05_ablation_loss_curves.svg")
