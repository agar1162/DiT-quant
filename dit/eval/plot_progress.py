"""Two-panel summary of the DiT on LIBERO-Spatial: (left) overall success per stage with 95% Wilson intervals,
TRI zero-shot -> 2k fine-tuning steps -> 30k BF16 -> 30k FP8 RTN; (right) 30k BF16 vs FP8 RTN per task, paired.

    python dit/eval/plot_progress.py [--out figures/dit_spatial_before_after.png]

Reads evals/<run>/summary.json (+ shard*.out for the paired episode counts). The BF16 and FP8 runs use
--episode-seed 0: the same 500 episodes and the same policy noise, so their difference is the FP8 effect alone.
"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STAGES = [("TRI checkpoint, zero-shot", "dit_base_tri", "stage"),
          ("Fine-tuned, 2k steps", "dit_spatial_ckpt2000_50trials", "stage"),
          ("Fine-tuned, 30k steps (BF16)", "dit30k_bf16_seed0_50trials", "bf16"),
          ("30k, FP8 RTN", "dit30k_fp8_rtn_seed0_50trials", "fp8")]
TASKS = ["between plate & ramekin", "next to ramekin", "from table center", "on cookie box", "in top drawer",
         "on ramekin", "next to cookie box", "on stove", "next to plate", "on wooden cabinet"]
# reference palette (categorical slots 1, 2) + neutral for the pre-FP8 stages
C = {"stage": "#b7c9de", "bf16": "#257de0", "fp8": "#f47230"}
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def episodes(evals, run):
    r = {}
    for f in glob.glob(str(evals / run / "shard*.out")):
        for line in open(f):
            m = re.match(r"task (\d+) trial (\d+): (success|fail)", line)
            if m:
                r[(int(m[1]), int(m[2]))] = m[3] == "success"
    return r


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=str(ROOT / "evals"))
    ap.add_argument("--out", default=str(ROOT / "figures/dit_spatial_before_after.png"))
    a = ap.parse_args()
    ev = Path(a.evals)
    summ = {run: json.load(open(ev / run / "summary.json")) for _, run, _ in STAGES}

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(11, 5.6), dpi=200, facecolor=SURF)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.55, left=0.2, right=0.97, top=0.78, bottom=0.13)

    # ---- left: overall success per stage
    ax = fig.add_subplot(gs[0]); ax.set_facecolor(SURF)
    n = len(STAGES)
    for i, (label, run, kind) in enumerate(STAGES):
        y = n - 1 - i
        k, N = summ[run]["successes"], summ[run]["episodes"]
        p = 100 * k / N
        lo, hi = (100 * v for v in wilson(k, N))
        ax.barh(y, p, height=0.56, color=C[kind], zorder=2)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=3)
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.1, y + 0.1], color=INK, lw=1.2, zorder=3)
        ax.text(max(hi, 3) + 2.5, y, f"{p:.1f}%", va="center", ha="left", fontsize=10.5, color=INK,
                fontweight="bold" if kind != "stage" else "normal")
    ax.set_yticks(range(n)); ax.set_yticklabels([s[0] for s in STAGES][::-1], fontsize=10, color=INK)
    ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 25)); ax.set_xticklabels([f"{x}%" for x in range(0, 101, 25)])
    ax.tick_params(axis="x", colors=INK2, labelsize=9, length=0); ax.tick_params(axis="y", length=0)
    for x in range(0, 101, 25):
        ax.axvline(x, color=GRID, lw=1, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Success rate, all 10 tasks (500 episodes each)", loc="left", fontsize=10.5, color=INK, pad=10)
    ax.text(0, -0.85, "Whiskers: 95% confidence interval.", fontsize=8, color=INK2, transform=ax.transData)

    # ---- right: per task, BF16 vs FP8 RTN (paired)
    bx = fig.add_subplot(gs[1]); bx.set_facecolor(SURF)
    pb, pf = summ[STAGES[2][1]]["per_task"], summ[STAGES[3][1]]["per_task"]
    for i in range(10):
        y = 9 - i
        b, f = pb[str(i)]["successes"], pf[str(i)]["successes"]
        bx.plot([b, f], [y, y], color="#c8c8c8", lw=2, zorder=2, solid_capstyle="round")
        o = 0.16 if b == f else 0.0          # equal scores: both markers stay visible, side by side vertically
        bx.scatter([b], [y + o], s=58, color=C["bf16"], edgecolor=SURF, linewidth=1.2, zorder=4)
        bx.scatter([f], [y - o], s=52, marker="D", color=C["fp8"], edgecolor=SURF, linewidth=1.2, zorder=5)
        d = f - b
        bx.text(51.3, y, "0" if d == 0 else f"{d:+d}".replace("-", "\u2212"), va="center", ha="center", fontsize=9, color=INK2)
    bx.text(51.3, 9.75, "FP8 −\nBF16", va="bottom", ha="center", fontsize=7.5, color=INK2, linespacing=1.1)
    bx.set_yticks(range(10)); bx.set_yticklabels([f"t{i} {TASKS[i]}" for i in range(10)][::-1], fontsize=9, color=INK)
    bx.set_xlim(43.5, 52.2); bx.set_ylim(-0.6, 10.4); bx.set_xticks(range(44, 51, 2))
    bx.set_xticklabels([f"{x}" for x in range(44, 51, 2)])
    bx.tick_params(axis="x", colors=INK2, labelsize=9, length=0); bx.tick_params(axis="y", length=0)
    for x in range(44, 51, 2):
        bx.axvline(x, color=GRID, lw=1, zorder=1)
    bx.axvline(50, color="#9a9a9a", lw=1, ls=(0, (2, 2)), zorder=1)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_title("30k model per task: successes out of 50", loc="left", fontsize=10.5, color=INK, pad=10)
    h = [bx.scatter([], [], s=50, color=C["bf16"], label="BF16"),
         bx.scatter([], [], s=45, marker="D", color=C["fp8"], label="FP8 RTN")]
    bx.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.06), ncol=2, frameon=False, fontsize=9,
              labelcolor=INK2, handletextpad=0.3, columnspacing=1.2)

    eb, ef = episodes(ev, STAGES[2][1]), episodes(ev, STAGES[3][1])
    keys = set(eb) & set(ef)
    only_b = sum(eb[x] and not ef[x] for x in keys)
    only_f = sum(ef[x] and not eb[x] for x in keys)
    p = mcnemar_exact(only_b, only_f)

    fig.text(0.02, 0.965, "Multi-Task DiT on LIBERO-Spatial: fine-tuning takes it from 0% to 97%, and FP8 keeps it there",
             fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905,
             "FP8 RTN: weights rounded to nearest on the FP8 (E4M3) grid, no AWQ / GPTQ; static activation scales. "
             f"BF16 and FP8 ran the same {len(keys)} episodes with the same\npolicy noise: they disagree on "
             f"{only_b + only_f} episodes ({only_b} solved only by BF16, {only_f} only by FP8; McNemar p = {p:.2f}). "
             "LIBERO standard initial states; held-out from training.",
             fontsize=8.6, color=INK2, va="top", linespacing=1.45)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=SURF)
    print("wrote", a.out, {run: summ[run]["successes"] for _, run, _ in STAGES}, "paired", only_b, only_f, p)


if __name__ == "__main__":
    main()
