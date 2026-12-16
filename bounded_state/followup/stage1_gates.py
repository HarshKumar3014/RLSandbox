"""stage1_gates.py - read the saved attempts of a run and print the numbers the stage-1 gates and the
step-50 check ask for. CPU only.

    python stage1_gates.py runs/g_w_mix_0                 # sampled attempts saved by `rl --save_rollouts`
    python stage1_gates.py runs/C_w0 --window 25          # the same, first and last 25 steps side by side
    python stage1_gates.py --transcripts eval/w_mix_0_m25.jsonl [more.jsonl]   # greedy evaluation files

What the columns mean is in NEXT_EXPERIMENTS.md, sections 4 to 6.
"""
import argparse
import collections
import gzip
import json
import os

mean = lambda v: sum(v) / len(v) if v else float("nan")
LABELS = ("alpha", "recent", "nextuse", "other", "ambiguous", "short")


def load(run):
    path = run if run.endswith(".gz") else os.path.join(run, "rollouts.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def scored(ro):
    """Resets worth looking at: the model had moved on, and a later chunk really started from the carry."""
    return [x for x in ro["log"] if x.get("consumed") and x.get("advanced")]


def note_score(ro):
    """Mean over scored resets where something was needed of: position kept x share of needed values kept."""
    w = [x["pc_ok"] * x["fid_needed"] for x in scored(ro) if x.get("needed")]
    return mean(w) if w else None


def summary(ros, title):
    hard = [r for r in ros if r["k"] >= 8]
    wipes = [x for r in hard for x in scored(r)]
    noted = [x for x in wipes if x.get("has_note")]
    print(f"\n--- {title}: {len(ros)} attempts, {len(hard)} with 8 or 16 registers, {len(wipes)} scored resets ---")
    if not wipes:
        print("  no scored resets")
        return {}
    out = {"valid": mean([x["dup"] == 0 and x["missing"] == 0 for x in noted]),
           "no_note": 1 - len(noted) / len(wipes)}
    shares = {lab: mean([x["follows"] == lab for x in noted]) for lab in LABELS}
    nf = [x["needed_first"] for x in noted if x["needed_first"] is not None]
    out.update(shares=shares, needed_first=mean(nf))
    print(f"  notes listing every register exactly once: {out['valid']:.1%}   resets without a note: {out['no_note']:.1%}")
    print("  notes follow:  " + "   ".join(f"{lab} {shares[lab]:.1%}" for lab in LABELS))
    print(f"  needed registers ahead of all others: {out['needed_first']:.1%} of {len(nf)} resets where something was needed")
    kept = [x["pc_ok"] * x["fid_needed"] for x in wipes if x.get("needed")]
    print(f"  needed values that survive the cut: {mean(kept):.1%}   resets with nothing needed: {mean([not x.get('needed') for x in wipes]):.1%}")
    print(f"  lines per chunk: {mean([x['lines'] for r in hard for x in r['log']]):.1f}   scored resets per attempt: {len(wipes) / len(hard):.1f}"
          f"   lines redone after a reset: {mean([x.get('redone', 0) for r in hard for x in r['log'][1:]]):.2f}")
    for k in (4, 8, 16):
        sub = [r["reward"] for r in ros if r["k"] == k]
        if sub:
            print(f"  sampled accuracy, {k:>2} registers: {mean(sub):.1%}  (n={len(sub)})")
    out["acc_hard"] = mean([r["reward"] for r in hard])

    groups = collections.defaultdict(list)
    for r in hard:
        groups[(r["step"], r["group"])].append(r)
    groups = [g for g in groups.values() if len(g) > 1]
    first = lambda r: next((tuple(x.get("order", [])[:4]) for x in scored(r) if x.get("has_note")), None)
    distinct = [len({first(r) for r in g if first(r)}) for g in groups]
    mixed = [g for g in groups if 0 < sum(r["reward"] for r in g) < len(g)]
    gaps = []
    for g in mixed:
        good = [note_score(r) for r in g if r["reward"] == 1 and note_score(r) is not None]
        bad = [note_score(r) for r in g if r["reward"] < 1 and note_score(r) is not None]
        if good and bad:
            gaps.append(mean(good) - mean(bad))
    out.update(distinct=mean(distinct), mixed=len(mixed) / len(groups) if groups else float("nan"),
               link=mean([d > 0 for d in gaps]), gap=mean(gaps))
    print(f"  groups (8+ registers): {len(groups)}   different note orders at the first reset, per group: {out['distinct']:.1f}")
    print(f"  groups with mixed outcomes: {out['mixed']:.1%}")
    print(f"  in mixed groups, right attempts had the better notes in {out['link']:.1%} of {len(gaps)} groups (mean gap {out['gap']:+.2f})")
    return out


def verdict(out):
    """Gate G1 (validity and shares) and G2 (variety and signal), thresholds from NEXT_EXPERIMENTS.md section 5."""
    if not out:
        return
    s = out["shares"]
    checks = [("G1 notes valid in at least 99% of cases", out["valid"] >= 0.99),
              ("G1 at least 90% of notes follow one of the three strategies", s["alpha"] + s["recent"] + s["nextuse"] >= 0.90),
              ("G1 each strategy has at least a 20% share", min(s["alpha"], s["recent"], s["nextuse"]) >= 0.20),
              ("G2 attempts in a group differ in note order", out["distinct"] >= 2),
              ("G2 at least 25% of groups have mixed outcomes", out["mixed"] >= 0.25),
              ("G2 right attempts have the better notes in most mixed groups", out["link"] > 0.5)]
    print("\n  checks for a mixed warm-up (ignore for an alphabetical one):")
    for name, ok in checks:
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")


def transcripts(paths):
    for path in paths:
        eps = [json.loads(line) for line in open(path, encoding="utf-8")]
        print(f"\n--- {path}: {len(eps)} greedy episodes ---")
        for N in sorted({e["N"] for e in eps}):
            row = []
            for name, ks in (("all", (4, 8, 16)), ("4 reg", (4,)), ("8 reg", (8,)), ("16 reg", (16,)), ("8 or 16", (8, 16))):
                sub = [e["reward"] for e in eps if e["N"] == N and e.get("k", 0) in ks]
                row.append(f"{name} {mean(sub):.1%} (n={len(sub)})")
            print(f"  {N:>2} steps:  " + "   ".join(row))
        wipes = [x for e in eps if e.get("k", 0) >= 8 for x in e["log"] if x.get("consumed") and x.get("advanced") and x.get("has_note")]
        if wipes:
            print("  notes follow (8+ registers):  " + "   ".join(f"{lab} {mean([x['follows'] == lab for x in wipes]):.1%}" for lab in LABELS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--window", type=int, default=0)       # also print the first and the last WINDOW steps separately
    ap.add_argument("--transcripts", nargs="*", default=[])
    args = ap.parse_args()
    for run in args.runs:
        ros = load(run)
        steps = sorted({r["step"] for r in ros})
        print(f"\n===== {run}: steps {steps[0]}-{steps[-1]} =====")
        if args.window and len(steps) > 2 * args.window:
            summary([r for r in ros if r["step"] <= steps[0] + args.window - 1], f"first {args.window} steps")
            summary([r for r in ros if r["step"] > steps[-1] - args.window], f"last {args.window} steps")
        else:
            verdict(summary(ros, "all steps"))
    transcripts(args.transcripts)
