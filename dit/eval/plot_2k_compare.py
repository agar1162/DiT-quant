"""2k-step BF16 LIBERO-Spatial success per task: our DiT (our data + schedule) at 16 and 23 actions per policy call,
the DiT trained on Loren's data + schedule (23 actions), and Loren's SmolVLA (his table, 24 actions).

    python dit/eval/plot_2k_compare.py [--out figures/dit_2k_bf16_compare.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TASKS = ["between plate & ramekin", "next to ramekin", "from table center", "on cookie box", "in top drawer",
         "on ramekin", "next to cookie box", "on stove", "next to plate", "on wooden cabinet"]
LOREN_SMOLVLA_2K = [28, 18, 31, 23, 19, 5, 33, 26, 13, 23]          # Loren's table (Slack, 2026-12-01), 219/500
# reference palette, categorical slots 1-4 (validated order)
SERIES = [("DiT, our data + schedule, 16 actions/call", "dit2k_bf16", "#257de0", "o"),
          ("DiT, our data + schedule, 23 actions/call", "dit2k_bf16_a23", "#00b894", "s"),
          ("DiT, Loren's data + schedule, 23 actions/call", "dit_lerobot_2k_bf16_a23", "#f47230", "D"),
          ("SmolVLA (Loren), his setup, 24 actions/call", None, "#f2a600", "^")]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures/dit_2k_bf16_compare.png"))
    a = ap.parse_args()
    rows = []
    for label, run, color, marker in SERIES:
        if run is None:
            per = LOREN_SMOLVLA_2K
        else:
            d = json.load(open(ROOT / "evals" / f"{run}_seed0_50trials" / "summary.json"))
            per = [d["per_task"][str(t)]["successes"] for t in range(10)]
        rows.append((label, per, color, marker))

    fig = plt.figure(figsize=(11, 6.2), dpi=200, facecolor=SURF)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.55, left=0.03, right=0.98, top=0.78, bottom=0.17)

    # left: overall
    ax = fig.add_subplot(gs[0]); ax.set_facecolor(SURF)
    n = len(rows)
    for i, (label, per, color, _) in enumerate(rows):
        y = n - 1 - i
        tot = sum(per)
        ax.barh(y, tot / 5, height=0.55, color=color, zorder=2)
        ax.text(tot / 5 + 1.5, y, f"{tot / 5:.1f}%", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_yticks([]); ax.set_xlim(0, 80); ax.set_xticks(range(0, 81, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 81, 20)])
    ax.tick_params(axis="x", colors=INK2, labelsize=9, length=0)
    for x in range(0, 81, 20):
        ax.axvline(x, color=GRID, lw=1, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_title("Overall (500 episodes)", loc="left", fontsize=10.5, color=INK, pad=8)

    # right: per task dot plot
    bx = fig.add_subplot(gs[1]); bx.set_facecolor(SURF)
    off = [0.27, 0.09, -0.09, -0.27]
    for t in range(10):
        y = 9 - t
        if t in (1, 5):
            bx.axhspan(y - 0.45, y + 0.45, color="#fbeee6", zorder=0)
        vals = [r[1][t] for r in rows]
        bx.plot([min(vals), max(vals)], [y, y], color="#d0d0d0", lw=1.5, zorder=1)
        for (label, per, color, marker), o in zip(rows, off):
            bx.scatter([per[t]], [y + o], s=42, color=color, marker=marker, edgecolor=SURF, linewidth=1, zorder=3)
    bx.set_yticks(range(10)); bx.set_yticklabels([f"t{t} {TASKS[t]}" for t in range(10)][::-1], fontsize=9, color=INK)
    bx.set_xlim(-1, 51); bx.set_xticks(range(0, 51, 10)); bx.set_ylim(-0.6, 9.6)
    bx.tick_params(axis="x", colors=INK2, labelsize=9, length=0); bx.tick_params(axis="y", length=0)
    for x in range(0, 51, 10):
        bx.axvline(x, color=GRID, lw=1, zorder=0)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_title("Per task: successes out of 50 (ramekin tasks shaded)", loc="left", fontsize=10.5, color=INK, pad=8)

    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7, label=l) for l, _, c, m in rows]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.01), ncol=2, frameon=False, fontsize=9,
               labelcolor=INK2, handletextpad=0.3, columnspacing=1.6)
    fig.text(0.03, 0.965, "2,000 fine-tuning steps, BF16, LIBERO-Spatial: our setup vs Loren's",
             fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.915,
             "Same eval for every DiT row: LIBERO standard initial states, 400 steps, 30 settle steps, env seed 42, "
             "binarized gripper, episode seed 0.\nOn Loren's data and schedule the DiT drops to 28.8% and, like his "
             "SmolVLA, nearly fails the two ramekin tasks (t1, t5).",
             fontsize=8.8, color=INK2, va="top", linespacing=1.45)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=SURF)
    print("wrote", a.out, [(r[0][:20], sum(r[1])) for r in rows])


if __name__ == "__main__":
    main()
