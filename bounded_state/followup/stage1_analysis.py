"""stage1_analysis.py - read the stage-1 results back from the raw files. No model, no GPU.

This is a second, separate reading of the results. It does NOT import the training code or the gate
script: it parses each saved program, runs it with its own small interpreter, reads every note out of the
raw chunk text and labels its order itself. Where the training code also wrote a label into the log, the
two are compared and the disagreements counted.

    python stage1_analysis.py RESULTS_DIR                   # everything
    python stage1_analysis.py RESULTS_DIR --only eval,select

RESULTS_DIR holds eval/*.jsonl (or .jsonl.gz), extra_checks/eval/A_*.jsonl (or .gz) and runs/<run>/rollouts.jsonl.gz.

Sections
    check     the saved answers and note labels against this file's own interpreter and note reader
    eval      greedy accuracy before and after RL on the same 600 programs, with paired exact tests
    notes     note order before and after RL (greedy), and over training (sampled attempts)
    select    does the answer reward favour one note order inside a group of 8 attempts?
    split     how much of the accuracy change comes from the change in note order
    other     what the notes that follow neither rule are; the part of the note behind the cut
    top       needed-first notes: any sign of a note order that was not in the warm-up?
    situ      does the model choose the order that suits the moment?
    timing    lines per chunk, missing notes, redone lines (greedy)
    chunks    does the reward favour longer chunks? (sampled)
    collapse  what the alphabetical runs did on the 32-step programs
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------------------------------------
# an interpreter and a note reader of this file's own


def parse_program(text):
    lines = text.strip().split("\n")
    init = {m.group(1): int(m.group(2)) for m in re.finditer(r"([a-p])=(\d\d)", lines[0])}
    ops = []
    for ln in lines[1:-1]:
        m = re.fullmatch(r"\d+: ([a-p])=([a-p])(?:([+\-*])([a-p]|\d+))?", ln)
        assert m, ln
        d, a, s, b = m.groups()
        ops.append((d, a, s, (int(b) if b is not None and b.isdigit() else b)))
    query = re.fullmatch(r"query: ([a-p])", lines[-1]).group(1)
    return init, ops, query


def run(init, ops):
    """states[t] = register values after the first t lines. Arithmetic is modulo 100."""
    st, states = dict(init), [dict(init)]
    for d, a, s, b in ops:
        x = st[a]
        if s is not None:
            y = st[b] if isinstance(b, str) else b
            x = x + y if s == "+" else x - y if s == "-" else x * y
        st[d] = x % 100
        states.append(dict(st))
    return states


def needed_set(ops, query, t):
    """Registers that were changed in the first t lines and can still affect the answer."""
    live = {query}
    for d, a, s, b in reversed(ops[t:]):
        if d in live:
            live.discard(d)
            live.add(a)
            if isinstance(b, str):
                live.add(b)
    return live & {op[0] for op in ops[:t]}


def order_alpha(init):
    return sorted(init)


def order_recent(init, ops, t):
    lw = {}
    for i, op in enumerate(ops[:t], 1):
        lw[op[0]] = i
    regs = sorted(init)
    return sorted((r for r in regs if r in lw), key=lambda r: -lw[r]) + [r for r in regs if r not in lw]


def read_note(chunk):
    """Registers of the last complete note of a chunk, in the order written. None if the chunk has no note."""
    spans = re.findall(r"<mem>(.*?)</mem>", chunk, flags=re.S)
    if not spans:
        return None
    return re.findall(r"(?:^|;)([a-p])=\d\d(?=;|$)", spans[-1])


def label(written, init, ops, t, n=4):
    """alpha / recent / both / other / short, from the first n registers of the note."""
    if len(written) < n:
        return "short"
    a = order_alpha(init)[:n] == written[:n]
    r = order_recent(init, ops, t)[:n] == written[:n]
    return "both" if a and r else "alpha" if a else "recent" if r else "other"


def recency_score(written, init, ops, t, n=4):
    """How far the head of a note agrees with 'most recently written first', from -1 to +1: Kendall's tau
    between the note's first n registers and their ranks in the recency order. Label-free, so it also
    scores the notes that follow neither rule exactly."""
    rank = {r: i for i, r in enumerate(order_recent(init, ops, t))}
    head = [rank[r] for r in written[:n] if r in rank]
    if len(head) < 2:
        return None
    c = d = 0
    for i in range(len(head)):
        for j in range(i + 1, len(head)):
            c += head[i] < head[j]
            d += head[i] > head[j]
    return (c - d) / (c + d) if c + d else None


# ----------------------------------------------------------------------------------------------------------
# loading

_PROG = {}


def prog(text):
    if text not in _PROG:
        init, ops, q = parse_program(text)
        _PROG[text] = (init, ops, q, run(init, ops))
    return _PROG[text]


def resets(ep):
    """The scored resets of one attempt: the model had moved on, wrote a note, and a later chunk used it.
    Each gets this file's own label, read from the raw chunk text."""
    if "_resets" in ep:
        return ep["_resets"]
    init, ops, q, states = prog(ep["program"])
    out = ep["_resets"] = []
    for x, text in zip(ep["log"], ep["texts"]):
        if not (x.get("consumed") and x.get("advanced")):
            continue
        w = read_note(text)
        rec = {"t": x["cut"], "has_note": w is not None, "log": x}
        if w is not None:
            need = needed_set(ops, q, x["cut"])
            pos = {r: i for i, r in reversed(list(enumerate(w)))}
            rec.update(written=w, label=label(w, init, ops, x["cut"]), rec=recency_score(w, init, ops, x["cut"]),
                       valid=sorted(w) == sorted(init), need=need,
                       needed_first=(None if not need else
                                     all(r in pos for r in need) and max(pos[r] for r in need) < len(need)))
        out.append(rec)
    return out


def load_eval(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(l) for l in f]


def load_rollouts(run_dir):
    with gzip.open(Path(run_dir) / "rollouts.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


# ----------------------------------------------------------------------------------------------------------
# small statistics, no outside packages


def mcnemar(b, c):
    """Exact two-sided test for paired yes/no outcomes. b = right before, wrong after; c = the reverse."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (mid - half, mid + half)


def boot(units, stat, n=2000, seed=0):
    """95% interval of stat(list of units), resampling whole units (programs or groups)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = stat([units[rng.randrange(len(units))] for _ in units])
        if s is not None:
            vals.append(s)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def share(xs, key):
    return sum(1 for x in xs if x == key) / len(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ----------------------------------------------------------------------------------------------------------
# sections

RUNS = {"A_w0": ("w_alpha_0_before", "A_w0_step175"), "A_w1": ("w_alpha_1_before", "A_w1_step75"),
        "C_w0": ("w_mix_0_before", "C_w0_step200"), "C_w1": ("w_mix_1_before", "C_w1_step200")}
EXTRA = {"A_w0": "A_w0_step125_before_drop", "A_w1": "A_w1_step25_before_drop"}


def sec_check(root, EV, RO):
    print("\n##### check: saved numbers against this file's own interpreter and note reader")
    n = bad_gold = bad_rew = 0
    lab_same = lab_diff = 0
    diffs = Counter()
    for name, eps in list(EV.items()) + [(k, v) for k, v in RO.items()]:
        for ep in eps:
            init, ops, q, states = prog(ep["program"])
            gold = states[-1][q]
            n += 1
            if "gold_answer" in ep and ep["gold_answer"] != gold:
                bad_gold += 1
            if float(ep["pred"] is not None and ep["pred"] == gold) != ep["reward"]:
                bad_rew += 1
            for r in resets(ep):
                if not r["has_note"]:
                    continue
                theirs = r["log"].get("follows")
                mine = r["label"]
                same = (theirs == mine) or (mine == "both" and theirs == "ambiguous") or \
                       (theirs in ("nextuse", "ambiguous") and mine in ("other", "alpha", "recent"))
                if same:
                    lab_same += 1
                else:
                    lab_diff += 1
                    diffs[(theirs, mine)] += 1
    print(f"  attempts read: {n}   answers that differ from my interpreter: {bad_gold}   rewards that differ: {bad_rew}")
    print(f"  note labels: {lab_same} agree, {lab_diff} disagree {dict(diffs) if diffs else ''}")
    print("  (the training code also knows 'next use first'; a note it labels that way counts as agreeing here)")
    # same programs in every evaluation file?
    ref = [e["program"] for e in next(iter(EV.values()))]
    same = all([e["program"] for e in v] == ref for k, v in EV.items() if len(v) == len(ref))
    print(f"  the 600-program evaluation files all hold the same programs in the same order: {same}")
    train = {ep["program"] for eps in RO.values() for ep in eps}
    print(f"  evaluation programs that also appear in training attempts: {len(set(ref) & train)} of {len(set(ref))}")
    print(f"  duplicate programs inside the evaluation set: {len(ref) - len(set(ref))}")


def acc_table(eps):
    out = {}
    for N in (8, 16, 32):
        sub = [e for e in eps if e["N"] == N]
        hard = [e for e in sub if e["k"] >= 8]
        easy = [e for e in sub if e["k"] == 4]
        out[N] = (mean([e["reward"] for e in sub]), mean([e["reward"] for e in easy]), mean([e["reward"] for e in hard]),
                  len(sub), len(easy), len(hard))
    return out


def paired(before, after, sel):
    b = c = 0
    for x, y in zip(before, after):
        assert x["program"] == y["program"]
        if sel(x):
            b += x["reward"] > y["reward"]
            c += x["reward"] < y["reward"]
    return b, c, mcnemar(b, c)


def sec_eval(root, EV, RO):
    print("\n##### eval: greedy accuracy on the same 600 programs (200 per length), before and after RL")
    print("  'hard' = 8 or 16 registers, the programs where the 25-token note cannot hold everything")
    for run, (bf, af) in RUNS.items():
        B, A = EV[bf], EV[af]
        tb, ta = acc_table(B), acc_table(A)
        print(f"\n  {run}: {bf} -> {af}")
        for N in (8, 16, 32):
            for nm, i, sel in (("all ", 0, lambda e, N=N: e["N"] == N),
                               ("hard", 2, lambda e, N=N: e["N"] == N and e["k"] >= 8)):
                b, c, p = paired(B, A, sel)
                print(f"    {N:2d} steps {nm}: {pct(tb[N][i])} -> {pct(ta[N][i])}   lost {b:3d}, gained {c:3d}   p = {p:.3g}")
        if run in EXTRA:
            X = EV[EXTRA[run]]
            tx = acc_table(X)
            print(f"    before its drop ({EXTRA[run]}):")
            for N in (16, 32):
                for nm, i, sel in (("all ", 0, lambda e, N=N: e["N"] == N),
                                   ("hard", 2, lambda e, N=N: e["N"] == N and e["k"] >= 8)):
                    b, c, p = paired(B, X, sel)
                    print(f"    {N:2d} steps {nm}: {pct(tb[N][i])} -> {pct(tx[N][i])}   lost {b:3d}, gained {c:3d}   p = {p:.3g}")
    # the comparison that matters: mixed arm against alphabetical arm, same programs
    print("\n  arms pooled over their two seeds (400 paired episodes per length), gain in points:")
    for N in (16, 32):
        for nm, sel in (("all ", lambda e, N=N: e["N"] == N), ("hard", lambda e, N=N: e["N"] == N and e["k"] >= 8)):
            row = []
            for arm, pairs in (("mixed, step 200", [RUNS["C_w0"], RUNS["C_w1"]]),
                               ("alphabetical, before the drop", [("w_alpha_0_before", EXTRA["A_w0"]),
                                                                  ("w_alpha_1_before", EXTRA["A_w1"])])):
                units = []
                for bf, af in pairs:
                    units += [(y["reward"] - x["reward"]) for x, y in zip(EV[bf], EV[af]) if sel(x)]
                lo, hi = boot(units, lambda u: sum(u) / len(u))
                row.append(f"{arm}: {100 * sum(units) / len(units):+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            print(f"    {N:2d} steps {nm}:  " + "   ".join(row))


def note_stats(eps, sel=lambda e: e["k"] >= 8):
    rs = [r for e in eps if sel(e) for r in resets(e)]
    withn = [r for r in rs if r["has_note"]]
    labs = [r["label"] for r in withn]
    return {"resets": len(rs), "no_note": 1 - len(withn) / len(rs) if rs else None,
            "alpha": share(labs, "alpha"), "recent": share(labs, "recent"), "other": share(labs, "other"),
            "both": share(labs, "both"), "short": share(labs, "short"),
            "recency": mean([r["rec"] for r in withn]), "valid": mean([float(r["valid"]) for r in withn]),
            "needed_first": mean([float(r["needed_first"]) for r in withn if r["needed_first"] is not None])}


def sec_notes(root, EV, RO):
    print("\n##### notes: which order the notes follow (8 or 16 registers; scored resets only)")
    print("  recency = agreement of the note's first four registers with 'most recently written first', -1 to +1")
    print("\n  greedy, before -> after RL (interval: programs resampled, same programs before and after)")
    for run, (bf, af) in RUNS.items():
        sb, sa = note_stats(EV[bf]), note_stats(EV[af])

        def sums(rs):
            recs = [r["rec"] for r in rs if r["rec"] is not None]
            return (sum(r["label"] == "recent" for r in rs), len(rs), sum(recs), len(recs))

        def delta(units, key):
            i = 0 if key == "recent" else 2

            def stat(u):
                nb, db = sum(x[i] for x, _ in u), sum(x[i + 1] for x, _ in u)
                na, da = sum(y[i] for _, y in u), sum(y[i + 1] for _, y in u)
                return None if not db or not da else na / da - nb / db
            return boot(units, stat, n=2000)
        units = [(sums([r for r in resets(x) if r["has_note"]]), sums([r for r in resets(y) if r["has_note"]]))
                 for x, y in zip(EV[bf], EV[af]) if x["k"] >= 8]
        lo, hi = delta(units, "recent")
        lo2, hi2 = delta(units, "recency")
        print(f"    {run}: alpha {pct(sb['alpha'])} -> {pct(sa['alpha'])}   recent {pct(sb['recent'])} -> {pct(sa['recent'])}"
              f" (change [{100 * lo:+.1f}, {100 * hi:+.1f}])   other {pct(sb['other'])} -> {pct(sa['other'])}")
        print(f"          recency {sb['recency']:+.2f} -> {sa['recency']:+.2f} (change [{lo2:+.2f}, {hi2:+.2f}])"
              f"   all registers listed once {pct(sb['valid'])} -> {pct(sa['valid'])}"
              f"   no note {pct(sb['no_note'])} -> {pct(sa['no_note'])}")
    print("\n  sampled training attempts, by block of 25 steps")
    for run, eps in RO.items():
        last = max(e["step"] for e in eps)
        print(f"    {run} (steps 1-{last}):")
        for lo in range(1, last + 1, 25):
            s = note_stats([e for e in eps if lo <= e["step"] < lo + 25])
            hard = [e for e in eps if lo <= e["step"] < lo + 25 and e["k"] >= 8]
            print(f"      steps {lo:3d}-{min(lo + 24, last):3d}: alpha {pct(s['alpha'])}  recent {pct(s['recent'])}  other {pct(s['other'])}"
                  f"  recency {s['recency']:+.2f}  listed once {pct(s['valid'])}  no note {pct(s['no_note'])}"
                  f"  sampled accuracy (hard) {pct(mean([e['reward'] for e in hard]))}")


def attempt_order(ep):
    """One number per attempt: the mean recency score of its notes; and the label of its first scored note."""
    if "_order" not in ep:
        rs = [r for r in resets(ep) if r["has_note"]]
        ep["_order"] = (mean([r["rec"] for r in rs]), (rs[0]["label"] if rs else None))
    return ep["_order"]


def sec_select(root, EV, RO):
    print("\n##### select: inside a group of 8 attempts on one program, does the reward favour a note order?")
    print("  The update pushes towards attempts whose reward is above their group's mean. 'push' is the average of")
    print("  (reward - group mean) over attempts whose FIRST note follows the given order: positive = reinforced.")
    for run, eps in RO.items():
        if not run.startswith("C"):
            continue
        groups = defaultdict(list)
        for e in eps:
            if e["k"] >= 8:
                groups[(e["step"], e["group"])].append(e)
        rows = []
        for g in groups.values():
            mu = mean([e["reward"] for e in g])
            for e in g:
                rec, lab = attempt_order(e)
                rows.append((e["N"], e["k"], lab, e["reward"], e["reward"] - mu, rec, len({x["reward"] for x in g}) > 1))
        print(f"\n  {run}: {len(groups)} groups with 8 or 16 registers, {len(rows)} attempts")
        for nm, sel in (("all lengths", lambda r: True), ("16-21 steps", lambda r: r[0] <= 21),
                        ("22-27 steps", lambda r: 22 <= r[0] <= 27), ("28-32 steps", lambda r: r[0] >= 28),
                        (" 8 registers", lambda r: r[1] == 8), ("16 registers", lambda r: r[1] == 16)):
            sub = [r for r in rows if sel(r)]
            line = f"    {nm}: "
            for lab in ("alpha", "recent", "other"):
                s = [r for r in sub if r[2] == lab]
                line += f"{lab} n={len(s):4d} right {pct(mean([r[3] for r in s]))} push {mean([r[4] for r in s]) or 0:+.3f}   "
            print(line)
        # within-group slope of reward on recency, groups resampled
        units = []
        for g in groups.values():
            pts = [(attempt_order(e)[0], e["reward"]) for e in g]
            pts = [(x, y) for x, y in pts if x is not None]
            if len(pts) < 2:
                continue
            mx, my = mean([x for x, _ in pts]), mean([y for _, y in pts])
            units.append((sum((x - mx) * (y - my) for x, y in pts), sum((x - mx) ** 2 for x, _ in pts)))

        def slope(u):
            sxx = sum(b for _, b in u)
            return sum(a for a, _ in u) / sxx if sxx else None
        lo, hi = boot(units, slope, n=2000)
        print(f"    within-group slope of reward on the attempt's recency score: {slope(units):+.3f} [{lo:+.3f}, {hi:+.3f}]"
              "  (reward gained per unit of recency, same program)")


def sec_split(root, EV, RO):
    print("\n##### split: accuracy change in the mixed runs, split into 'more notes of the better order' and the rest")
    print("  greedy, 8 or 16 registers. Each episode is put in a bin by its mean recency score (or 'no reset').")
    print("  order part = before-accuracy of each bin x change in the bin's share; rest = change inside the bins.")

    def bin_of(ep):
        rec, _ = attempt_order(ep)
        return "none" if rec is None else "low" if rec < 0 else "mid" if rec < 0.67 else "high"
    for run in ("C_w0", "C_w1"):
        bf, af = RUNS[run]
        for N in (16, 32):
            B = [e for e in EV[bf] if e["N"] == N and e["k"] >= 8]
            A = [e for e in EV[af] if e["N"] == N and e["k"] >= 8]
            bins = ("none", "low", "mid", "high")
            sb = {b: [e["reward"] for e in B if bin_of(e) == b] for b in bins}
            sa = {b: [e["reward"] for e in A if bin_of(e) == b] for b in bins}
            tot = mean([e["reward"] for e in A]) - mean([e["reward"] for e in B])
            order = rest = 0.0
            for b in bins:
                wb, wa = len(sb[b]) / len(B), len(sa[b]) / len(A)
                ab = mean(sb[b]) if sb[b] else (mean(sa[b]) or 0.0)
                aa = mean(sa[b]) if sa[b] else ab
                order += (wa - wb) * ab
                rest += wa * (aa - ab)
            desc = "  ".join(f"{b}: {100 * len(sb[b]) / len(B):.0f}%->{100 * len(sa[b]) / len(A):.0f}% of episodes, "
                             f"right {pct(mean(sb[b]))}->{pct(mean(sa[b]))}" for b in bins)
            print(f"    {run} {N} steps: change {100 * tot:+.1f} points = order {100 * order:+.1f} + rest {100 * rest:+.1f}")
            print(f"        {desc}")


def sec_top(root, EV, RO):
    print("\n##### top: needed-first notes (every needed register ahead of all others), 8 or 16 registers")
    print("  If RL had found the ideal order, this share would rise INSIDE each order label, not only overall.")
    for run, eps in RO.items():
        last = max(e["step"] for e in eps)
        w = {"first 25 steps": [e for e in eps if e["step"] <= 25], "last 25 steps": [e for e in eps if e["step"] > last - 25]}
        print(f"  {run}:")
        for nm, sub in w.items():
            rs = [r for e in sub if e["k"] >= 8 for r in resets(e) if r["has_note"] and r["needed_first"] is not None]
            line = f"    {nm}: overall {pct(mean([float(r['needed_first']) for r in rs]))}"
            for lab in ("alpha", "recent", "other"):
                s = [float(r["needed_first"]) for r in rs if r["label"] == lab]
                line += f"   {lab} {pct(mean(s))} (n={len(s)})"
            print(line)
    print("  the same share if a note simply followed each rule, on the resets of these runs (no model involved):")
    for run, eps in RO.items():
        tot = Counter()
        hit = Counter()
        for e in eps:
            if e["k"] < 8:
                continue
            init, ops, q, _ = prog(e["program"])
            for r in resets(e):
                if not r["has_note"] or not r["need"]:
                    continue
                for nm, o in (("alpha", order_alpha(init)), ("recent", order_recent(init, ops, r["t"]))):
                    tot[nm] += 1
                    hit[nm] += set(o[:len(r["need"])]) == r["need"]
        print(f"    {run}: alpha {pct(hit['alpha'] / tot['alpha'])}   recent {pct(hit['recent'] / tot['recent'])}")


def sec_other(root, EV, RO):
    print("\n##### other: the notes that follow neither rule exactly, and the part of the note behind the cut")
    print("  sampled attempts, 8 or 16 registers")
    for run in ("C_w0", "C_w1"):
        eps = [e for e in RO[run] if e["k"] >= 8]
        last = max(e["step"] for e in eps)
        for nm, sub in (("first 25 steps", [e for e in eps if e["step"] <= 25]),
                        ("last 25 steps", [e for e in eps if e["step"] > last - 25])):
            cats, recs = Counter(), []
            for e in sub:
                init, ops, q, _ = prog(e["program"])
                for r in resets(e):
                    if not r["has_note"] or r["label"] != "other":
                        continue
                    w, ra = r["written"], order_recent(init, ops, r["t"])
                    recs.append(r["rec"])
                    if len(set(w)) < len(w):
                        cats["a register repeated"] += 1
                    elif w[0] == ra[0]:
                        cats["most recent register first, later ones out of order"] += 1
                    elif set(w[:4]) == set(ra[:4]):
                        cats["the four most recent, wrong order"] += 1
                    else:
                        cats["anything else"] += 1
            tot = sum(cats.values())
            print(f"    {run} {nm}: {tot} such notes, mean recency {mean(recs):+.2f};  " +
                  ";  ".join(f"{k} {100 * v / tot:.0f}%" for k, v in cats.most_common()))
    print("  whole note against the part that survives the cut:")
    for run, eps0 in RO.items():
        eps = [e for e in eps0 if e["k"] >= 8]
        last = max(e["step"] for e in eps)
        for nm, sub in (("first 25 steps", [e for e in eps if e["step"] <= 25]),
                        ("last 25 steps", [e for e in eps if e["step"] > last - 25])):
            rs = [(e, r) for e in sub for r in resets(e) if r["has_note"]]
            bad = mean([float(not r["valid"]) for e, r in rs])
            head = mean([float(len(set(r["written"][:5])) < min(5, len(r["written"]))) for e, r in rs])
            surv = mean([r["log"].get("fid_needed") for e, r in rs if r["log"].get("n_needed")])
            print(f"    {run} {nm}: notes with a register repeated or missing {pct(bad)}   the same among the first five"
                  f" {pct(head)}   needed values that survive the cut {pct(surv)}   scored resets per attempt {len(rs) / len(sub):.2f}")


def sec_situ(root, EV, RO):
    print("\n##### situ: does the model pick the order that suits the moment? (mixed runs, sampled, 8 or 16 registers)")
    print("  Resets where exactly one of the two rules would keep every needed register among the first four.")
    print("  gap = P(recent chosen | recent is the one that works) - P(recent chosen | alphabetical is the one that works)")
    for run in ("C_w0", "C_w1"):
        eps = [e for e in RO[run] if e["k"] >= 8]
        last = max(e["step"] for e in eps)

        def units(sub):
            groups = defaultdict(lambda: [0, 0, 0, 0])
            for e in sub:
                init, ops, q, _ = prog(e["program"])
                for r in resets(e):
                    if not r["has_note"] or r["label"] not in ("alpha", "recent") or not r["need"]:
                        continue
                    a_ok = r["need"] <= set(order_alpha(init)[:4])
                    r_ok = r["need"] <= set(order_recent(init, ops, r["t"])[:4])
                    if a_ok == r_ok:
                        continue
                    g = groups[(e["step"], e["group"])]
                    g[0 if a_ok else 2] += r["label"] == "recent"
                    g[1 if a_ok else 3] += 1
            return list(groups.values())

        def gap(u):
            a, b, c, d = (sum(x[i] for x in u) for i in range(4))
            return None if not b or not d else c / d - a / b
        for nm, sub in (("first 50 steps", [e for e in eps if e["step"] <= 50]),
                        ("last 50 steps", [e for e in eps if e["step"] > last - 50])):
            u = units(sub)
            lo, hi = boot(u, gap)
            print(f"    {run} {nm}: gap {100 * gap(u):+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")


def chunk_stats(eps):
    lines, redone, nonote, chunks = [], [], [], []
    for e in eps:
        chunks.append(len(e["texts"]))
        for x in e["log"]:
            if "cut" in x:                      # a chunk that ended in a reset
                lines.append(x["lines"])
                nonote.append(float(not x.get("has_note", False)))
            if "redone" in x:
                redone.append(x["redone"])
    return mean(lines), mean(nonote), mean(redone), mean(chunks)


def sec_timing(root, EV, RO):
    print("\n##### timing: what else changed (greedy, all register counts)")
    print("  lines = program lines written per chunk that ended in a reset; no note = such chunks without a note;")
    print("  redone = lines written again after a reset; chunks = chunks used per episode (limit 12)")
    for run, (bf, af) in RUNS.items():
        names = [("before", bf), ("after", af)] + ([("before its drop", EXTRA[run])] if run in EXTRA else [])
        print(f"  {run}:")
        for N in (16, 32):
            for nm, f in names:
                l, nn, rd, ch = chunk_stats([e for e in EV[f] if e["N"] == N])
                fails = Counter(e["failure"] for e in EV[f] if e["N"] == N)
                print(f"    {N} steps {nm:16s}: lines {l:.2f}  no note {pct(nn)}  redone {rd:.2f}  chunks {ch:.1f}"
                      f"  outcomes {dict(fails.most_common())}")


def sec_chunks(root, EV, RO):
    print("\n##### chunks: does the reward favour writing more lines before the note? (sampled, all steps)")
    print("  'long' = an attempt with 8 or more program lines in one chunk. push = reward - group mean, averaged.")
    for run, eps in RO.items():
        groups = defaultdict(list)
        for e in eps:
            groups[(e["step"], e["group"])].append(e)
        rows = defaultdict(lambda: ([], []))
        for g in groups.values():
            mu = mean([e["reward"] for e in g])
            for e in g:
                b = "16-21" if e["N"] <= 21 else "22-27" if e["N"] <= 27 else "28-32"
                rows[b][0 if max((x["lines"] for x in e["log"]), default=0) >= 8 else 1].append(e["reward"] - mu)
        print(f"    {run}: " + "   ".join(
            f"{b} steps: {100 * len(rows[b][0]) / (len(rows[b][0]) + len(rows[b][1])):.0f}% long, push {mean(rows[b][0]) or 0:+.3f}"
            f" (others {mean(rows[b][1]) or 0:+.3f})" for b in ("16-21", "22-27", "28-32")))
    n = Counter("16-21" if e["N"] <= 21 else "22-27" if e["N"] <= 27 else "28-32" for e in RO["C_w0"])
    print("    share of training programs by length: " + ", ".join(f"{k} steps {100 * v / sum(n.values()):.0f}%" for k, v in sorted(n.items())))
    print("  chunks that end in a reset without a note, share of attempts that have one, by block of 25 steps:")
    for run, eps in RO.items():
        last = max(e["step"] for e in eps)
        row = []
        for lo in range(1, last + 1, 25):
            sub = [e for e in eps if lo <= e["step"] < lo + 25 and e["N"] >= 28]
            row.append(pct(mean([float(any("cut" in x and not x.get("has_note", False) for x in e["log"])) for e in sub])).strip())
        print(f"    {run}, 28-32 steps: " + " ".join(row))


def sec_collapse(root, EV, RO):
    print("\n##### collapse: the alphabetical runs on 32-step programs after RL (greedy)")
    for run in ("A_w0", "A_w1"):
        bf, af = RUNS[run]
        A = [e for e in EV[af] if e["N"] == 32]
        hit12 = mean([float(len(e["texts"]) >= 12) for e in A])
        nopred = mean([float(e["pred"] is None) for e in A])
        # where is the first chunk without a note, and how many lines did that chunk hold
        first_missing, lines_there, reached = [], [], []
        for e in A:
            reached.append(max([x.get("cut", 0) for x in e["log"]] + [0]))
            for x in e["log"]:
                if "cut" in x and not x.get("has_note", False):
                    first_missing.append(x["chunk"])
                    lines_there.append(x["lines"])
                    break
        print(f"  {run} ({af}): used all 12 chunks {pct(hit12)}   no answer given {pct(nopred)}   "
              f"episodes with a chunk that ends without a note {pct(len(first_missing) / len(A))}")
        print(f"      first such chunk: number {mean(first_missing):.1f} on average, holding {mean(lines_there):.1f} lines;"
              f" furthest line reached, mean {mean(reached):.1f} of 32")
        tr = RO[run]
        last = max(e["step"] for e in tr)
        print("      sampled training attempts, share right by program length:")
        for lo in range(1, last + 1, 25):
            sub = [e for e in tr if lo <= e["step"] < lo + 25]
            row = "  ".join(f"{a}-{b} steps {pct(mean([e['reward'] for e in sub if a <= e['N'] <= b]))}"
                            f" (n={sum(a <= e['N'] <= b for e in sub)})" for a, b in ((16, 21), (22, 27), (28, 31), (32, 32)))
            print(f"        steps {lo:3d}-{min(lo + 24, last):3d}: {row}")
    ex = next((e for e in EV[RUNS["A_w1"][1]] if e["N"] == 32 and e["k"] == 4), None)
    if ex:
        print("\n  one 32-step, 4-register episode of A_w1 after RL, chunk by chunk (first 5 chunks):")
        for i, t in enumerate(ex["texts"][:5]):
            print(f"    --- chunk {i} ---")
            for ln in t.split("\n"):
                print("      " + ln)
        print(f"    ... {len(ex['texts'])} chunks in all; answer given: {ex['pred']}; right answer: {ex.get('gold_answer')}")


SECTIONS = {"check": sec_check, "eval": sec_eval, "notes": sec_notes, "other": sec_other, "select": sec_select,
            "split": sec_split, "top": sec_top, "situ": sec_situ, "timing": sec_timing, "chunks": sec_chunks,
            "collapse": sec_collapse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    root = Path(a.root)
    EV = {}
    for f in sorted(list((root / "eval").glob("*_before.jsonl*")) + list((root / "eval").glob("*_step*.jsonl*")) +
                    list((root / "extra_checks" / "eval").glob("A_*.jsonl*"))):
        EV[f.name.split(".jsonl")[0]] = load_eval(f)
    RO = {r: load_rollouts(root / "runs" / r) for r in ("A_w0", "A_w1", "C_w0", "C_w1")}
    for name in (a.only.split(",") if a.only else SECTIONS):
        SECTIONS[name](root, EV, RO)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
