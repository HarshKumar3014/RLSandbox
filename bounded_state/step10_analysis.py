"""step10_analysis.py - turn the logs into the tables and figures for the report.

    python step10_analysis.py                      # reads gpu_results/logs, writes gpu_results/analysis/
    python step10_analysis.py LOGDIR OUTDIR        # other folders

It reads two kinds of files and never needs a GPU or the model:
  transcripts_*.jsonl   one line per evaluated episode (steps 4-6): mode, m, N, oracle, reward, failure
  rl_*.log              one JSON line per RL step, plus a held-out {"step": s, "eval": {...}} line every 25 steps (step 9)

What it writes:
  table_conditions.csv        accuracy and outcome breakdown for every evaluated condition (before RL)
  table_rl.csv                every RL run: held-out accuracy at the start and the end, and update health
  fig1_conditions.png         accuracy vs program length, shared warm-up, at 100 and 25 carried tokens
  fig2_outcomes_before_rl.png why episodes failed, per condition (before RL)
  fig3_rl_training_reward.png reward during RL training
  fig4_rl_heldout.png         held-out accuracy during RL, per program length
  fig5_outcomes_rl.png        outcome breakdown before and after RL
  table_by_k.csv              accuracy (95% CI) per stage, program length and k
  fig6_oracle_corruption.png  correct-state oracles at m=25 and the corruption test at m=100
  fig7_state_budget.png       accuracy vs state budget m (25/50/100/200), before RL
Figures 3-5 are skipped until step 9 logs exist.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")                       # draw to files; no screen needed on a server
import matplotlib.pyplot as plt

LOGS = sys.argv[1] if len(sys.argv) > 1 else "gpu_results/logs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "gpu_results/analysis"
os.makedirs(OUT, exist_ok=True)

# One colour per memory condition, the same in every figure. A separate set for the failure kinds.
COND = {"full": "#257de0", "tail": "#f47230", "learned": "#00b894"}
COND_NAME = {"full": "full context", "tail": "tail", "learned": "learned note"}
KINDS = ["correct", "bad_state", "good_state_bad_resume", "other"]
KIND_COLOR = {"correct": "#d9d9d9", "bad_state": "#6a4ce2", "good_state_bad_resume": "#f2a600", "other": "#ee7fac"}
KIND_NAME = {"correct": "correct", "bad_state": "state lost", "good_state_bad_resume": "state fine, resumed wrong", "other": "other"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})
mean = lambda v: sum(v) / len(v) if v else float("nan")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    print("wrote", os.path.join(OUT, name))


def end_labels(ax, items, x, dx=6):
    """Name each line at its right end. items = [(y, text)]. Labels that would overlap are pushed apart."""
    lo, hi = ax.get_ylim()
    gap, placed = (hi - lo) * 0.075, []
    items = sorted(items)
    for y, _ in items:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    shift = mean(placed) - mean([y for y, _ in items])            # keep the stack centred on the line ends
    for (y, text), y_text in zip(items, [q - shift for q in placed]):
        ax.annotate(text, (x, y), xytext=(dx, (y_text - y) / (hi - lo) * ax.get_window_extent().height * 72 / ax.figure.dpi),
                    textcoords="offset points", va="center", fontsize=9, color=INK)


# ----------------------------------------------------------------------------------------------------------
# Part A: before RL. Every evaluated episode, grouped by (stage, mode, m, oracle, N).
# ----------------------------------------------------------------------------------------------------------
import random


def ci95(xs, n_boot=1000, seed=0):
    """95% percentile bootstrap interval of the mean (example-level uncertainty, not across training seeds)."""
    if not xs:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    ms = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1]


def oracle_label(r):
    o = r.get("oracle")
    return "budget" if o is True else (o or "no")       # older transcripts store True for the budget oracle


def k_of(r):
    return r.get("k") or len(r["program"].split("\n")[0].split()) - 1   # "init: a=.. b=.." -> k


cells, by_k = defaultdict(list), defaultdict(list)
for path in sorted(glob.glob(os.path.join(LOGS, "transcripts_*.jsonl"))):
    stage = os.path.basename(path)[len("transcripts_"):-len(".jsonl")]
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        key = (stage, r["mode"], r["m"] if r["mode"] != "full" else "-", oracle_label(r), r.get("corrupt") or "-")
        cells[key + (r["N"],)].append(r)
        by_k[key + (r["N"], k_of(r))].append(r)
        by_k[key + ("all", k_of(r))].append(r)

rows = []
for (stage, mode, m, oracle, corrupt, N), eps in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0][:5])) + (kv[0][5],)):
    share = {k: sum(e["failure"] == k for e in eps) / len(eps) for k in KINDS}
    acc = [e["reward"] for e in eps]
    lo, hi = ci95(acc)
    hit = [e["reward"] for e in eps if e.get("corrupted")]
    rows.append([stage, mode, m, oracle, corrupt, N, len(eps), f"{mean(acc):.3f}", f"{lo:.3f}", f"{hi:.3f}"]
                + [f"{share[k]:.3f}" for k in KINDS[1:]]
                + ([f"{len(hit) / len(eps):.3f}", f"{mean(hit):.3f}"] if corrupt != "-" else ["", ""]))
write_csv("table_conditions.csv", ["stage", "mode", "carried_tokens", "correct_state_given", "corruption", "program_length",
                                   "episodes", "accuracy", "ci95_low", "ci95_high", "state_lost", "state_fine_resumed_wrong",
                                   "other", "share_corrupted", "accuracy_on_corrupted"], rows)

rows = []
for (stage, mode, m, oracle, corrupt, N, k), eps in sorted(by_k.items(), key=lambda kv: tuple(map(str, kv[0]))):
    acc = [e["reward"] for e in eps]
    lo, hi = ci95(acc)
    rows.append([stage, mode, m, oracle, corrupt, N, k, len(eps), f"{mean(acc):.3f}", f"{lo:.3f}", f"{hi:.3f}",
                 f"{sum(e['failure'] == 'bad_state' for e in eps) / len(eps):.3f}"])
write_csv("table_by_k.csv", ["stage", "mode", "carried_tokens", "correct_state_given", "corruption", "program_length", "k",
                             "episodes", "accuracy", "ci95_low", "ci95_high", "state_lost"], rows)

# fig 6: what a correct state is worth, and whether the model uses its state (shared warm-up, before RL).
# Left: learned-25 with its own note vs correct states (budget-cut / needed registers only / complete).
# Right: learned-100 own note vs one register corrupted at the first reset (accuracy on the corrupted episodes).
def acc_ci(stage, N, corrupted_only=False):
    eps = [e for key, v in cells.items() if key[0] == stage and key[5] == N for e in v]
    if corrupted_only:
        eps = [e for e in eps if e.get("corrupted")]
    xs = [e["reward"] for e in eps]
    return (mean(xs), *ci95(xs)) if xs else None

panels = [("learned note, 25 tokens: own note vs correct states",
           [("own\nnote", "eval2_learned_25", False), ("correct state,\ncut to 25 tokens", "eval2_learned_25_oracle_budget", False),
            ("needed registers\nonly", "eval2_learned_25_oracle_needed", False), ("complete\nstate", "eval2_learned_25_oracle_full", False)]),
          ("learned note, 100 tokens: does the model use its note?",
           [("own\nnote", "eval2_learned_100", False), ("unneeded register\ncorrupted", "eval2_learned_100_corrupt_unneeded", True),
            ("needed register\ncorrupted", "eval2_learned_100_corrupt_needed", True)])]
if any(acc_ci(st, N) for _, bars in panels for _, st, _ in bars for N in (16, 32)):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, gridspec_kw={"width_ratios": [4, 3]})
    shades = ["#bcd4f6", "#257de0"]
    for ax, (title, bars) in zip(axes, panels):
        for i, (label, st, only) in enumerate(bars):
            for j, N in enumerate((16, 32)):
                v = acc_ci(st, N, only)
                if v:
                    x = i + (j - 0.5) * 0.38
                    ax.bar(x, v[0], width=0.36, color=shades[j], label=f"{N}-step programs" if i == 0 else None)
                    ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK2, capsize=2, lw=1)
                    ax.text(x, v[2] + 0.02, f"{v[0]:.0%}", ha="center", fontsize=8)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("final-answer accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("Before RL (shared warm-up): correct states and corrupted states\n"
                 "corrupted: accuracy on the episodes where a register could be corrupted; error bars: 95% bootstrap intervals",
                 x=0.06, ha="left", fontsize=10)
    fig.subplots_adjust(wspace=0.1, top=0.78)
    save(fig, "fig6_oracle_corruption.png")

own = [(k, v) for k, v in cells.items() if k[3] == "no" and k[4] == "-" and k[5] != 64]  # own memory, no corruption
prefix = "eval_" if any(k[0].startswith("eval_") for k, _ in own) else "eval2_"
shared = {(k[0], k[1], k[2], k[3], k[5]): v for k, v in own if k[0].startswith(prefix)}  # shared warm-up, before RL

# fig 7: accuracy vs the state budget m (shared warm-up, before RL, own memory). Full context as a reference line.
# learned at m = 200 equals m = 100 (a complete note is at most ~78 tokens), so it is not evaluated separately.
sweep = defaultdict(dict)
for (stage, md, mm, orc, cor, N), eps in cells.items():
    if stage.startswith("eval2_") and "N64" not in stage and orc == "no" and cor == "-":
        sweep[(md, N)][mm] = eps
if len({mm for (md, _), d in sweep.items() if md != "full" for mm in d}) >= 3:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, N in zip(axes, (16, 32)):
        for md in ("tail", "learned"):
            pts = sorted((mm, [e["reward"] for e in eps]) for mm, eps in sweep.get((md, N), {}).items())
            if pts:
                xs = [p[0] for p in pts]
                ys = [mean(p[1]) for p in pts]
                cis = [ci95(p[1]) for p in pts]
                ax.errorbar(xs, ys, yerr=[[y - c[0] for y, c in zip(ys, cis)], [c[1] - y for y, c in zip(ys, cis)]],
                            color=COND[md], lw=2, marker="o", ms=5, capsize=2, label=COND_NAME[md])
        full = sweep.get(("full", N), {}).get("-")
        if full:
            ax.axhline(mean([e["reward"] for e in full]), color=COND["full"], lw=1.5, ls="--", label="full context")
        ax.set_xscale("log", base=2)
        ax.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"])
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("tokens carried across a reset (m)")
        ax.set_title(f"{N}-step programs", loc="left", fontsize=10)
    axes[0].set_ylabel("final-answer accuracy")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Before RL (shared warm-up): accuracy vs state budget. Minimal state: 20 / 40 / 72 tokens for "
                 "k = 4 / 8 / 16", x=0.06, ha="left", fontsize=10)
    fig.subplots_adjust(top=0.82)
    save(fig, "fig7_state_budget.png")
if shared:
    # fig 1: accuracy vs program length. Full context has no token limit, so it appears in both panels as the reference.
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, m in zip(axes, (100, 25)):
        ends = []
        for mode in COND:
            pts = sorted((N, mean([e["reward"] for e in eps])) for (_, md, mm, _, N), eps in shared.items()
                         if md == mode and (mode == "full" or mm == m))
            if pts:
                ax.plot([str(n) for n, _ in pts], [a for _, a in pts], color=COND[mode], lw=2, marker="o", ms=6)
                ends.append((pts[-1][1], f"{COND_NAME[mode]}  {pts[-1][1]:.0%}"))
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.2, 2.2)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(f"{m} tokens carried across a reset", loc="left", fontsize=10)
        ax.set_xlabel("program length (steps)")
        end_labels(ax, ends, 2)
    axes[0].set_ylabel("final-answer accuracy")
    fig.suptitle("Before RL: one shared warm-up checkpoint, three memory conditions", x=0.06, ha="left", fontsize=11)
    fig.subplots_adjust(wspace=0.75, right=0.8, top=0.82)
    save(fig, "fig1_conditions.png")

    # fig 2: why episodes failed. One bar per condition and program length; segments add up to 100%.
    bars = [(f"{COND_NAME[md]}{'' if md == 'full' else f', {mm} tok'}  N={N}", eps)
            for (_, md, mm, _, N), eps in sorted(shared.items(), key=lambda kv: (list(COND).index(kv[0][1]), -int(str(kv[0][2]).replace('-', '0')), kv[0][4]))
            if N in (16, 32)]
    fig, ax = plt.subplots(figsize=(8.4, 0.36 * len(bars) + 1.3))
    for i, (label, eps) in enumerate(bars):
        left = 0.0
        for k in KINDS:
            w = sum(e["failure"] == k for e in eps) / len(eps)
            ax.barh(i, w, left=left, height=0.62, color=KIND_COLOR[k], edgecolor="white", linewidth=1.5, label=KIND_NAME[k] if i == 0 else None)
            if w >= 0.07:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color=INK if k in ("correct", "good_state_bad_resume") else "white")
            left += w
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(False)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, handlelength=1.2, columnspacing=1.4)
    ax.set_title("Before RL: outcome of each episode (first reset that went wrong)", loc="left", fontsize=11, pad=26)
    save(fig, "fig2_outcomes_before_rl.png")

# ----------------------------------------------------------------------------------------------------------
# Part B: RL runs (step 9). File name: rl_<mode>_s<seed>[_shape].log
# ----------------------------------------------------------------------------------------------------------
runs = []
for path in sorted(glob.glob(os.path.join(LOGS, "rl*_*_s*.log"))):
    parts = os.path.basename(path)[:-4].split("_")
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.startswith("{")]
    train = [r for r in recs if "reward" in r]
    if train:
        runs.append({"name": os.path.basename(path)[:-4], "set": parts[0], "mode": parts[1], "seed": parts[2], "shaped": len(parts) > 3,
                     "train": train, "evals": [r for r in recs if "eval" in r]})
if not runs:
    print("no RL logs in", LOGS, "- figures 3 to 5 are made after step 9")
    sys.exit(0)

rows = []
for r in runs:
    upd = [t for t in r["train"] if not t.get("skipped")]
    first, last = (r["evals"][0], r["evals"][-1]) if r["evals"] else ({"step": "", "eval": {}}, {"step": "", "eval": {}})
    rows.append([r["name"], r["mode"], r["seed"], "yes" if r["shaped"] else "no", len(r["train"]), len(r["train"]) - len(upd),
                 f"{mean([t['reward'] for t in r['train'][:20]]):.3f}", f"{mean([t['reward'] for t in r['train'][-20:]]):.3f}"]
                + [f"{first['eval'].get(f'acc_N{N}', float('nan')):.3f}" for N in (8, 16, 32)]
                + [f"{last['eval'].get(f'acc_N{N}', float('nan')):.3f}" for N in (8, 16, 32)]
                + [last["step"], f"{mean([t['groups_with_signal'] for t in r['train']]):.2f}", f"{mean([t['rel_update'] for t in upd]):.5f}",
                   f"{mean([t['approx_kl'] for t in upd]):.5f}", f"{mean([t['dlogp_good'] > 0 for t in upd]):.2f}",
                   f"{mean([t.get('t_act', 0) + t.get('t_learn', 0) for t in upd]):.0f}"])
write_csv("table_rl.csv", ["run", "mode", "seed", "shaped", "steps", "steps_skipped", "train_reward_first20", "train_reward_last20",
                           "heldout_N8_start", "heldout_N16_start", "heldout_N32_start", "heldout_N8_end", "heldout_N16_end", "heldout_N32_end",
                           "last_eval_step", "groups_with_signal", "rel_update", "approx_kl", "share_steps_good_more_likely", "seconds_per_step"], rows)

# rl = first attempt (trained on 8-16 steps); rl2 = second attempt (24-32 steps, KL penalty, guardrails); rl2gate = its 50-step test
SET_NOTE = {"rl": "first attempt, trained on 8-16 steps", "rl2": "second attempt, trained on 24-32 steps", "rl2gate": "50-step test of the second attempt"}
for run_set, shaped in [(st, sh) for st in ("rl", "rl2gate", "rl2") for sh in (False, True)]:
    sub = [r for r in runs if r["shaped"] == shaped and r["set"] == run_set]
    if not sub:
        continue
    tag = ("" if run_set == "rl" else "_" + run_set) + ("_shaped" if shaped else "")
    note = f": {SET_NOTE[run_set]}" + (", with the small resumption reward" if shaped else "")
    n_seeds = max(sum(r["mode"] == md for r in sub) for md in COND)
    seeds_note = f"thin lines: single seeds, thick: mean of {n_seeds}" if n_seeds > 1 else "one seed"

    # fig 3: training reward, smoothed over 10 steps (a single step is 64 episodes and noisy).
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ends, x_end = [], 1
    for md in COND:
        curves = []
        for r in (r for r in sub if r["mode"] == md):
            y = [t["reward"] for t in r["train"]]
            curves.append([mean(y[max(0, i - 9):i + 1]) for i in range(len(y))])
            ax.plot(range(1, len(y) + 1), curves[-1], color=COND[md], lw=0.8, alpha=0.45)
        if curves:
            n = min(map(len, curves))
            avg = [mean([c[i] for c in curves]) for i in range(n)]
            ax.plot(range(1, n + 1), avg, color=COND[md], lw=2)
            stopped = "" if n >= max(len(r["train"]) for r in sub) else f" (stopped at step {n})"
            ends.append((avg[-1], f"{COND_NAME[md]}  {avg[-1]:.0%}{stopped}"))
            x_end = max(x_end, max(map(len, curves)))
    ax.set_xlim(0, x_end * 1.02)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("RL step")
    ax.set_ylabel("share of sampled episodes correct")
    ax.set_title(f"RL training reward{note}\n(10-step average; {seeds_note})", loc="left", fontsize=10)
    end_labels(ax, ends, x_end * 1.02, dx=4)
    fig.subplots_adjust(right=0.7)
    save(fig, f"fig3_rl_training_reward{tag}.png")

    # fig 4: held-out accuracy (greedy, fixed programs) every 25 steps, one panel per program length.
    if any(r["evals"] for r in sub):
        # Sized for a printed page: about 8.5 in wide, so the labels are still near 7 pt when the figure is shrunk to a text column.
        fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.4), sharey=True)
        for ax, N in zip(axes, (8, 16, 32)):
            ends, x_end = [], 1
            for md in COND:
                series = [[(e["step"], e["eval"][f"acc_N{N}"]) for e in r["evals"]] for r in sub if r["mode"] == md and r["evals"]]
                for s in series:
                    ax.plot(*zip(*s), color=COND[md], lw=0.8, alpha=0.45)
                if series:
                    n = min(map(len, series))
                    xs, avg = [p[0] for p in series[0][:n]], [mean([s[i][1] for s in series]) for i in range(n)]
                    ax.plot(xs, avg, color=COND[md], lw=2, marker="o", ms=4)
                    ends.append((avg[-1], f"{COND_NAME[md]}  {avg[-1]:.0%}"))
                    x_end = max(x_end, xs[-1])
            ax.set_xlim(left=-x_end * 0.04, right=x_end * 1.04)
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
            ax.set_title(f"{N}-step programs", loc="left", fontsize=10)
            ax.set_xlabel("RL step")
            end_labels(ax, ends, x_end * 1.04, dx=4)
        axes[0].set_ylabel("held-out accuracy")
        fig.suptitle(f"Held-out accuracy during RL{note}\n({seeds_note})", x=0.07, y=0.99, ha="left", va="top", fontsize=10.5)
        fig.subplots_adjust(left=0.07, right=0.843, wspace=1.1, top=0.76)    # the gaps hold the names at the line ends
        save(fig, f"fig4_rl_heldout{tag}.png")

        # fig 5: outcome breakdown at the first and the last held-out evaluation (mean over seeds), 16- and 32-step programs.
        bars = []
        for md in COND:
            ev = [r["evals"] for r in sub if r["mode"] == md and r["evals"]]
            for N in (16, 32):
                for which, idx in (("before RL", 0), ("after RL", -1)):
                    if ev:
                        share = {k: mean([e[idx]["eval"][f"{k}_N{N}"] for e in ev]) for k in KINDS[1:]}
                        share["correct"] = mean([e[idx]["eval"][f"acc_N{N}"] for e in ev])
                        bars.append((f"{COND_NAME[md]}  N={N}  {which}", share))
        fig, ax = plt.subplots(figsize=(8.4, 0.36 * len(bars) + 1.3))
        for i, (label, share) in enumerate(bars):
            left = 0.0
            for k in KINDS:
                w = share[k]
                ax.barh(i, w, left=left, height=0.62, color=KIND_COLOR[k], edgecolor="white", linewidth=1.5, label=KIND_NAME[k] if i == 0 else None)
                if w >= 0.07:
                    ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color=INK if k in ("correct", "good_state_bad_resume") else "white")
                left += w
        ax.set_yticks(range(len(bars)), [b[0] for b in bars])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(False)
        ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, handlelength=1.2, columnspacing=1.4)
        ax.set_title(f"Outcome of held-out episodes before and after RL{note}", loc="left", fontsize=11, pad=26)
        save(fig, f"fig5_outcomes_rl{tag}.png")
