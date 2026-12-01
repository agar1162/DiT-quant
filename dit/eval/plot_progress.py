"""Per-task LIBERO-Spatial successes: TRI zero-shot -> 2k fine-tuning steps -> 30k steps BF16 and FP8 RTN.

    python dit/eval/plot_progress.py [--out figures/dit_spatial_before_after.png]

Reads evals/*/summary.json. The 30k BF16 and FP8 rows come from the paired runs (--episode-seed 0: the same policy
noise in every episode), so their per-task difference is the FP8 effect alone.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

EVALS = {"base": "dit_base_tri", "k2": "dit_spatial_ckpt2000_50trials",
         "bf16": "dit30k_bf16_seed0_50trials", "fp8": "dit30k_fp8_rtn_seed0_50trials"}
SHORT = ["between plate and ramekin", "next to ramekin", "from table center", "on cookie box", "in top drawer",
         "on ramekin", "next to cookie box", "on stove", "next to plate", "on wooden cabinet"]
BLUE, MID, ORANGE = "#257de0", "#84b9f3", "#e8710a"
INK, INK2, GRID, SURF, BAND = "#191919", "#666666", "#e4e4e4", "#ffffff", "#e6f0fc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=str(Path(__file__).resolve().parents[2] / "evals"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "figures/dit_spatial_before_after.png"))
    a = ap.parse_args()
    per = {k: json.load(open(Path(a.evals) / v / "summary.json"))["per_task"] for k, v in EVALS.items()}
    s = lambda k, i: per[k][str(i)]["successes"]
    tot = {k: sum(v["successes"] for v in d.values()) for k, d in per.items()}

    fig, ax = plt.subplots(figsize=(8.4, 6.9), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    n, dy = 10, 0.14                     # the two 30k markers sit just above (BF16) / below (FP8) the row
    for i in range(n):
        y = n - 1 - i
        b, m, bf, fp = s("base", i), s("k2", i), s("bf16", i), s("fp8", i)
        if i == 4:
            ax.add_patch(Rectangle((-6, y - 0.45), 64, 0.9, color=BAND, zorder=0, clip_on=False))
        ax.plot([b, max(bf, fp)], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([b], [y], s=70, facecolor=SURF, edgecolor=BLUE, linewidth=2, zorder=3)
        ax.scatter([m], [y], s=70, facecolor=MID, edgecolor=SURF, linewidth=1.5, zorder=4)
        ax.text(m, y + 0.3, f"{m}", va="bottom", ha="center", fontsize=7.5, color=INK2)
        ax.scatter([bf], [y + dy], s=64, facecolor=BLUE, edgecolor=SURF, linewidth=1.5, zorder=5)
        ax.scatter([fp], [y - dy], s=62, marker="D", facecolor=ORANGE, edgecolor=SURF, linewidth=1.5, zorder=6)
        ax.text(max(bf, fp) + 1.4, y, f"{bf} / {fp}", va="center", ha="left", fontsize=9, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"t{i} {SHORT[i]}" for i in range(n)][::-1], fontsize=10)
    for lbl in ax.get_yticklabels():
        t4 = lbl.get_text().startswith("t4")
        lbl.set_color("#1b64be" if t4 else INK); lbl.set_fontweight("bold" if t4 else "normal")
    ax.set_xlim(-2, 57); ax.set_ylim(-0.6, n - 0.2); ax.set_xticks(range(0, 51, 10))
    ax.tick_params(axis="x", colors=INK2, labelsize=9, length=0); ax.tick_params(axis="y", length=0)
    ax.xaxis.tick_top()
    for x in range(0, 51, 10):
        ax.axvline(x, color=GRID, lw=1, zorder=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(56.5, n - 0.35, "BF16 / FP8", ha="right", va="bottom", fontsize=8, color=INK2)

    pct = lambda k: f"{tot[k]}/500 = {tot[k] / 5:.1f}%"
    fig.text(0.02, 0.985, "Multi-Task DiT on LIBERO-Spatial: fine-tuning, then FP8", fontsize=13, fontweight="bold",
             color=INK, va="top")
    fig.text(0.02, 0.948,
             f"Successes out of 50 per task.  TRI zero-shot {pct('base')};  2,000 fine-tuning steps {pct('k2')};\n"
             f"30,000 steps: BF16 {pct('bf16')}, FP8 RTN (round-to-nearest weights, no AWQ / GPTQ) {pct('fp8')}.\n"
             "30k rows paired: same 500 episodes and policy noise (episode seed 0). LIBERO standard initial states, "
             "env seed 42.",
             fontsize=8.5, color=INK2, va="top", linespacing=1.4)
    h = [ax.scatter([], [], s=60, facecolor=SURF, edgecolor=BLUE, linewidth=2, label="TRI zero-shot"),
         ax.scatter([], [], s=60, facecolor=MID, edgecolor=SURF, label="2k steps"),
         ax.scatter([], [], s=60, facecolor=BLUE, edgecolor=SURF, label="30k BF16"),
         ax.scatter([], [], s=55, marker="D", facecolor=ORANGE, edgecolor=SURF, label="30k FP8 RTN")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, -0.11), ncol=4, frameon=False, fontsize=9,
              labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=SURF)
    print("wrote", a.out, {k: tot[k] for k in tot})


if __name__ == "__main__":
    main()
