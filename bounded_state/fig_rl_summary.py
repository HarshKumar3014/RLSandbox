"""fig_rl_summary.py - Figure 1 of the report, from the RL training logs.

    python fig_rl_summary.py LOGS_DIR OUT.png

(a) first RL attempt and (b) second RL attempt: held-out accuracy on the 32-step tracking programs at every
    25-step check (thin lines: the two seeds; thick line: their mean while both are running).
(c) outcome of those 32-step episodes before RL and after the second attempt (mean of the two seeds).

Reads the {"step": ..., "eval": {...}} lines that `bounded_state_rl.py rl` writes. No model, no GPU.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS, OUT = sys.argv[1], sys.argv[2]
MODES = [("full", "full context", "#257de0"), ("tail", "tail", "#f47230"), ("learned", "learned note", "#00b894")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOMES = [("acc", "correct", "#d9d9d9", INK), ("bad_state", "state lost", "#6a4ce2", "white"),
            ("good_state_bad_resume", "resumed wrong", "#f2a600", INK), ("other", "other", "#ee7fac", INK)]


def checks(name):
    """step -> held-out check of one run (a resumed run repeats steps: the later line wins)."""
    out = {}
    with open(f"{LOGS}/{name}.log") as fh:
        for line in fh:
            if line.startswith("{") and '"eval"' in line:
                rec = json.loads(line)
                out[rec["step"]] = rec["eval"]
    return out


plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.labelcolor": INK})
fig = plt.figure(figsize=(5.5, 1.32), dpi=300)
gs_lines = fig.add_gridspec(1, 2, left=0.105, right=0.49, top=0.795, bottom=0.255, wspace=0.13)
gs_bars = fig.add_gridspec(1, 1, left=0.712, right=0.972, top=0.795, bottom=0.255)
ax_a, ax_b = fig.add_subplot(gs_lines[0]), fig.add_subplot(gs_lines[1])
ax_c = fig.add_subplot(gs_bars[0])

# where each line's name goes: (x, y, horizontal alignment, vertical alignment)
NAMES = {"a": {"full": (200, 81, "right", "top"), "tail": (200, 26, "right", "bottom"), "learned": (60, 40, "left", "bottom")},
         "b": {"full": (200, 90, "right", "top"), "tail": (200, 38, "right", "top"), "learned": (12, 65, "left", "bottom")}}
for ax, prefix, key, title in ((ax_a, "rl", "a", "(a) First attempt"), (ax_b, "rl2", "b", "(b) Second attempt")):
    for mode, label, colour in MODES:
        runs = [checks(f"{prefix}_{mode}_s{seed}") for seed in (0, 1)]
        for run in runs:
            steps = sorted(run)
            ax.plot(steps, [100 * run[s]["acc_N32"] for s in steps], color=colour, lw=0.6, alpha=0.45, zorder=2)
        both = sorted(set(runs[0]) & set(runs[1]))
        mean = [50 * (runs[0][s]["acc_N32"] + runs[1][s]["acc_N32"]) for s in both]
        ax.plot(both, mean, color=colour, lw=1.6, zorder=3, solid_capstyle="round")
        ax.plot(both[-1], mean[-1], "o", ms=3.6, color=colour, mec="white", mew=0.7, zorder=4, clip_on=False)
        x, y, ha, va = NAMES[key][mode]
        ax.text(x, y, label, ha=ha, va=va, color=INK, fontsize=7)
    ax.set_xlim(-6, 206)
    ax.set_ylim(-3, 104)
    ax.set_xticks([0, 100, 200])
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"] if ax is ax_a else [])
    ax.set_xlabel("RL step", labelpad=1.5)
    ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=3)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=2, pad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
ax_a.set_ylabel("32-step accuracy", labelpad=2)

# (c) outcomes before RL (step 0) and after the second attempt (step 200, mean of two seeds)
rows = []
for mode, label, _ in MODES:
    runs = [checks(f"rl2_{mode}_s{seed}") for seed in (0, 1)]
    for when, step in (("before", 0), ("after", 200)):
        rows.append((f"{label}, before" if when == "before" else "after", [50 * (runs[0][step][f"{k}_N32"] + runs[1][step][f"{k}_N32"]) for k, *_ in OUTCOMES]))
for i, (name, shares) in enumerate(rows):
    y, left = len(rows) - 1 - i, 0.0
    for (key, label, colour, ink), share in zip(OUTCOMES, shares):
        if share <= 0:
            continue
        ax_c.barh(y, share, left=left, height=0.8, color=colour, edgecolor="white", linewidth=0.8,
                  label=label if i == len(rows) - 1 else None, zorder=2)
        if share >= 11:
            ax_c.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center_baseline", color=ink, fontsize=6, zorder=3)
        left += share
    print(f"{name:14s}", " ".join(f"{label} {share:5.1f}" for (_, label, *_), share in zip(OUTCOMES, shares)))
ax_c.set_yticks(range(len(rows)))
ax_c.set_yticklabels([name for name, _ in reversed(rows)])
ax_c.set_xlim(0, 100)
ax_c.set_xticks([0, 50, 100])
ax_c.set_xticklabels(["0%", "50%", "100%"])
ax_c.set_xlabel("share of 32-step episodes", labelpad=1.5)
ax_c.set_title("(c) Outcomes", loc="left", x=-0.78, fontsize=7.5, color=INK, pad=3)
ax_c.tick_params(length=2, pad=2)
ax_c.tick_params(axis="y", length=0)
for side in ("top", "right", "left"):
    ax_c.spines[side].set_visible(False)
handles, labels = ax_c.get_legend_handles_labels()
order = [labels.index(label) for _, label, *_ in OUTCOMES if label in labels]
ax_c.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower right", bbox_to_anchor=(1.02, 0.99),
            ncol=2, frameon=False, fontsize=6.3, handlelength=0.9, handleheight=0.8, handletextpad=0.35,
            columnspacing=0.9, labelspacing=0.15, borderaxespad=0)
fig.savefig(OUT, dpi=300)
print("wrote", OUT)
