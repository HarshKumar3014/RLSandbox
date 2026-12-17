"""stage1b_analysis.py - the analysis fixed in STAGE1B_PLAN.md (sections 4 and 8). No model, no GPU.

    python stage1b_analysis.py ROOT [--stop 200] [--window 50] [--json numbers.json]

ROOT holds runs/<run>/rollouts.jsonl.gz, logs/<run>.log and eval8/<name>.jsonl (eight seeds of 50 programs per length).
Like stage1_analysis.py, which it reuses, it does not import the training code: programs are re-run by that file's own
interpreter and every note is read from the raw chunk text.

Arms (one switch, rl --reward_scope): C/A = all tokens get the true advantage (stage 1), S = none, N = note tokens
only, R = everything except the note. Runs of one matched set start from the same weights with the same seed, so at
every step they are given the same program; sampled measures are therefore compared program by program.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import stage1_analysis as A

SETS = {"mixed w0": ["C_w0", "S_w0", "N_w0", "R_w0"], "mixed w1": ["C_w1", "S_w1", "N_w1", "R_w1"], "mixed w2": ["C_w2", "S_w2"],
        "alpha w0": ["A_w0", "AN_w0"], "alpha w1": ["A_w1", "AN_w1", "AS_w1"]}
REF = {"mixed w0": "S_w0", "mixed w1": "S_w1", "mixed w2": "S_w2", "alpha w0": "A_w0", "alpha w1": "A_w1"}
WARM = {r: ("w_alpha_" if r.startswith("A") else "w_mix_") + r[-1] for rs in SETS.values() for r in rs}
OUT = {}                                     # every number that is printed, for the figures


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, pct=True, sign=False):
    if x is None:
        return "   n/a"
    return f"{100 * x:{'+' if sign else ''}6.1f}" if pct else f"{x:{'+' if sign else ''}6.2f}"


def ci(units, pct=True):
    """mean and 95% interval of a list of per-program values (programs resampled 2,000 times)."""
    units = [u for u in units if u is not None]
    if len(units) < 2:
        return None, None, None, len(units)
    lo, hi = A.boot(units, lambda u: sum(u) / len(u))
    return sum(units) / len(units), lo, hi, len(units)


def show(m, lo, hi, n, pct=True):
    if m is None:
        return f"   n/a (n={n})"
    star = "*" if (lo > 0 or hi < 0) else " "
    return f"{fmt(m, pct, True)} [{fmt(lo, pct, True).strip()}, {fmt(hi, pct, True).strip()}]{star} n={n}"


# ---- per-program measures on sampled attempts (a "program" = the 8 attempts of one group of one step) ----

def m_recent(g):
    labs = [r["label"] for e in g for r in A.resets(e) if r["has_note"]]
    return A.share(labs, "recent")


def m_recency(g):
    return mean([r["rec"] for e in g for r in A.resets(e) if r["has_note"]])


def m_lines(g):
    return mean([x["lines"] for e in g for x in e["log"] if "cut" in x])


def m_nonote(g):
    return mean([float(not x.get("has_note", False)) for e in g for x in e["log"] if "cut" in x])


def m_reward(g):
    return mean([e["reward"] for e in g])


MEASURES = [("recent-first notes, share", m_recent, True, lambda g: g[0]["k"] >= 8),
            ("recency score, -1 to +1", m_recency, False, lambda g: g[0]["k"] >= 8),
            ("lines per chunk", m_lines, False, lambda g: True),
            ("chunks ending without a note, share (28-32 steps)", m_nonote, True, lambda g: g[0]["N"] >= 28),
            ("sampled accuracy, hard programs", m_reward, True, lambda g: g[0]["k"] >= 8)]


def load_ro(run_dir):
    """Saved attempts of a run. A run that is still going has an unfinished last block: read up to it."""
    import gzip
    out = []
    try:
        with gzip.open(Path(run_dir) / "rollouts.jsonl.gz", "rt") as f:
            for line in f:
                out.append(json.loads(line))
    except (EOFError, json.JSONDecodeError, OSError):
        pass
    last = max((e["step"] for e in out), default=0)
    done = {s for s, n in Counter(e["step"] for e in out).items() if n == 64}
    return [e for e in out if e["step"] in done], last


def groups_of(eps):
    out = defaultdict(list)
    for e in eps:
        out[(e["step"], e["group"])].append(e)
    return out


def sec_sampled(RO, stop, window):
    print(f"\n##### 1. Sampled notes and behaviour during training (steps {stop - window + 1}-{stop}), arm minus reference, same programs")
    print("  reference = the shuffled-reward run S of the set (for the alphabetical sets: the stage-1 run A).")
    print("  [interval] = 95%, programs resampled; * = the interval excludes zero. n = programs compared.")
    for sname, runs in SETS.items():
        have = [r for r in runs if r in RO]
        ref = REF[sname]
        if ref not in RO or len(have) < 2:
            continue
        G = {r: groups_of(RO[r]) for r in have}
        last = {r: max(k[0] for k in G[r]) for r in have}
        print(f"\n  {sname}: " + ", ".join(f"{r} (to step {last[r]})" for r in have))
        bad = sum(G[r][k][0]["program"] != G[ref][k][0]["program"] for r in have for k in G[r] if k in G[ref])
        print(f"    same program at the same step in every run of the set: {'yes' if bad == 0 else f'NO, {bad} differ'}")
        for title, fn, pct, sel in MEASURES:
            print(f"    {title}")
            for r in have:
                hi = min(stop, last[r], last[ref])                      # a stopped run is compared up to its last step
                keys = [k for k in G[r] if hi - window < k[0] <= hi and k in G[ref] and sel(G[r][k])]
                first = [fn(G[r][k]) for k in G[r] if k[0] <= 25 and sel(G[r][k])]
                level = [fn(G[r][k]) for k in keys]
                line = f"      {r:6s} steps 1-25 {fmt(mean(first), pct)}   steps {hi - window + 1}-{hi} {fmt(mean(level), pct)}"
                if r != ref:
                    d = [(fn(G[r][k]) - fn(G[ref][k])) if fn(G[r][k]) is not None and fn(G[ref][k]) is not None else None for k in keys]
                    res = ci(d, pct)
                    line += f"   minus {ref}: {show(*res, pct=pct)}"
                    OUT[f"sampled|{sname}|{title}|{r}"] = res
                else:
                    own = mean(level) - mean(first) if mean(level) is not None and mean(first) is not None else None
                    line += f"   own change {fmt(own, pct, True)}"
                    OUT[f"sampled|{sname}|{title}|{r}|own"] = own
                print(line)


def sec_trend(RO):
    print("\n##### 2. Sampled recent-first share and lines per chunk by block of 25 steps (hard programs for the share)")
    for sname, runs in SETS.items():
        for r in runs:
            if r not in RO:
                continue
            G = groups_of(RO[r])
            last = max(k[0] for k in G)
            a = [fmt(mean([m_recent(g) for k, g in G.items() if lo <= k[0] < lo + 25 and g[0]["k"] >= 8])).strip() for lo in range(1, last + 1, 25)]
            b = [f"{mean([m_lines(g) for k, g in G.items() if lo <= k[0] < lo + 25]) or 0:.2f}" for lo in range(1, last + 1, 25)]
            c = [fmt(mean([m_nonote(g) for k, g in G.items() if lo <= k[0] < lo + 25 and g[0]["N"] >= 28])).strip() for lo in range(1, last + 1, 25)]
            print(f"  {r:6s} recent {' '.join(a)} | lines {' '.join(b)} | no note (28-32) {' '.join(c)}")
            OUT[f"trend|{r}"] = {"recent": a, "lines": b, "nonote": c}


# ---- greedy evaluation on 400 fixed programs per length ----

def load_ev(root, name):
    p = Path(root) / "eval8" / f"{name}.jsonl"
    return A.load_eval(p) if p.exists() else None


def acc(eps, N, hard):
    return mean([e["reward"] for e in eps if e["N"] == N and (e["k"] >= 8 or not hard)])


STEPS = (200, 175, 150, 125, 100, 75, 50, 25)


def sec_greedy(root, stop):
    print("\n##### 3. Greedy evaluation, 400 programs per length (hard = 8 or 16 registers), paired by program")
    print("  a = all programs of that length, h = hard ones. p = exact paired test on the same programs.")
    for sname, runs in SETS.items():
        ref = REF[sname]
        EV = {}
        for r in runs:
            d = {}
            for k in STEPS:
                ev = load_ev(root, f"{r}_step{k}") if k <= stop else None
                if ev:
                    d[k] = ev
            if d:
                EV[r] = d
        if len(EV) < 2 or ref not in EV:
            continue
        print(f"\n  {sname}   (an arm is compared with {ref} at the steps both were evaluated at; {ref} ends at step {max(EV[ref])})")
        bf0 = load_ev(root, WARM[ref] + "_before")
        if bf0:
            names0 = ("correct", "bad_state", "good_state_bad_resume", "other")
            f0 = {N: Counter(e["failure"] for e in bf0 if e["N"] == N) for N in (16, 32)}
            l0, nn0, _, ch0 = A.chunk_stats([e for e in bf0 if e["N"] == 32])
            ns0 = A.note_stats(list(bf0))
            print(f"    {WARM[ref]} before RL:   " + "   ".join(f"{N}{'h' if h else 'a'} {fmt(acc(bf0, N, h)).strip()}" for N in (8, 16, 32) for h in (False, True)))
            print("           outcomes " + "   ".join(
                f"{N} steps: " + ", ".join(f"{n} {100 * f0[N][n] / sum(f0[N].values()):.0f}%" for n in names0) for N in (16, 32)))
            print(f"           32 steps: lines per chunk {l0:.2f}, chunks per episode {ch0:.1f}, chunks without a note {fmt(nn0).strip()}% | notes: recent "
                  f"{fmt(ns0['recent']).strip()}%, alphabetical {fmt(ns0['alpha']).strip()}%, well-formed {fmt(ns0['valid']).strip()}%, needed-first {fmt(ns0['needed_first']).strip()}%")
            OUT[f"greedy|{WARM[ref]}|before"] = {"acc": {f"{N}{'h' if h else 'a'}": acc(bf0, N, h) for N in (8, 16, 32) for h in (False, True)},
                                                 "outcomes": {N: {n: f0[N][n] / sum(f0[N].values()) for n in names0} for N in f0},
                                                 "lines32": l0, "nonote32": nn0, "recent": ns0["recent"], "alpha": ns0["alpha"], "valid": ns0["valid"]}
        for r, d in EV.items():
            bf = load_ev(root, WARM[r] + "_before")
            for k in sorted(d, reverse=True):
                ev = d[k]
                cells = []
                for N in (8, 16, 32):
                    for hard in (False, True):
                        b = acc(bf, N, hard) if bf else None
                        cell = f"{N}{'h' if hard else 'a'} {fmt(b).strip()}->{fmt(acc(ev, N, hard)).strip()}"
                        if bf and (N, hard) in ((16, True), (32, False)):
                            assert all(x["program"] == y["program"] for x, y in zip(bf, ev))
                            _, _, p = A.paired(bf, ev, lambda e: e["N"] == N and (e["k"] >= 8 or not hard))
                            cell += f" (p={p:.3g})"
                            OUT[f"greedy_before_after|{r}|{k}|{N}{'h' if hard else 'a'}"] = (b, acc(ev, N, hard), p)
                        cells.append(cell)
                print(f"    {r:6s} step {k}: before -> after   " + "   ".join(cells))
                fails = {N: Counter(e["failure"] for e in ev if e["N"] == N) for N in (16, 32)}
                tot = {N: sum(fails[N].values()) for N in fails}
                names = ("correct", "bad_state", "good_state_bad_resume", "other")
                print("           outcomes " + "   ".join(
                    f"{N} steps: " + ", ".join(f"{name} {100 * fails[N][name] / tot[N]:.0f}%" for name in names) for N in (16, 32)))
                l, nn, rd, ch = A.chunk_stats([e for e in ev if e["N"] == 32])
                ns = A.note_stats([e for e in ev])
                h12 = mean([float(len(e["texts"]) >= 12) for e in ev if e["N"] == 32])
                print(f"           32 steps: lines per chunk {l:.2f}, chunks per episode {ch:.1f}, chunks without a note {fmt(nn).strip()}%, "
                      f"used all 12 chunks {fmt(h12).strip()}% | notes: recent {fmt(ns['recent']).strip()}%, alphabetical {fmt(ns['alpha']).strip()}%, "
                      f"well-formed {fmt(ns['valid']).strip()}%, needed-first {fmt(ns['needed_first']).strip()}%")
                OUT[f"greedy|{r}|{k}"] = {"acc": {f"{N}{'h' if h else 'a'}": acc(ev, N, h) for N in (8, 16, 32) for h in (False, True)},
                                          "outcomes": {N: {name: fails[N][name] / tot[N] for name in names} for N in fails},
                                          "lines32": l, "nonote32": nn, "hit12": h12, "recent": ns["recent"], "alpha": ns["alpha"],
                                          "valid": ns["valid"], "needed_first": ns["needed_first"]}
        for k in sorted(EV[ref], reverse=True):
            arms = [r for r in EV if r != ref and k in EV[r]]
            if not arms:
                continue
            print(f"    accuracy at step {k}, arm minus {ref}, same programs (the 8h column was added after the runs):")
            for r in arms:
                ev, rv = EV[r][k], EV[ref][k]
                assert len(ev) == len(rv) and all(x["program"] == y["program"] for x, y in zip(ev, rv))
                row = []
                for N, hard in ((8, True), (16, True), (16, False), (32, True), (32, False)):   # 8h was added after the runs
                    sel = lambda e: e["N"] == N and (e["k"] >= 8 or not hard)
                    d = [x["reward"] - y["reward"] for x, y in zip(ev, rv) if sel(x)]
                    _, _, p = A.paired(rv, ev, sel)
                    res = ci(d)
                    row.append(f"{N}{'h' if hard else 'a'} {show(*res)} p={p:.3g}")
                    OUT[f"greedy_diff|{sname}|{r}|{k}|{N}{'h' if hard else 'a'}"] = res + (p,)
                print(f"      {r:6s} " + "   ".join(row))


# ---- the held-out checks logged during each run (50 programs per length, greedy) ----

def sec_checks(root):
    print("\n##### 4. Held-out checks during the runs (greedy, 50 programs per length): 32-step accuracy by step,")
    print("       and the stage-1 guardrail condition (more than 20 points below the start at two checks in a row)")
    for sname, runs in SETS.items():
        for r in runs:
            p = Path(root) / "logs" / f"{r}.log"
            if not p.exists():
                continue
            ev = {}
            corr = defaultdict(list)
            for line in open(p, errors="replace"):
                if not line.startswith("{"):
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if "eval" in d:
                    ev[d["step"]] = d["eval"]
                for k in ("corr_note", "corr_rest"):
                    if k in d and d[k] == d[k]:
                        corr[k].append(d[k])
            if not ev:
                continue
            steps = sorted(ev)
            start, low, trip = ev[steps[0]]["acc_N32"], 0, None
            for s in steps[1:]:
                low = low + 1 if ev[s]["acc_N32"] < start - 0.20 else 0
                if low >= 2 and trip is None:
                    trip = s
            row = " ".join(f"{ev[s]['acc_N32']:.2f}" for s in steps)
            emp = " ".join(f"{ev[s]['empty_carry_N32']:.2f}" for s in steps)
            cc = "   ".join(f"{k} mean {mean(v):+.3f} over {len(v)} steps" for k, v in corr.items())
            print(f"  {r:6s} acc_N32 {row} | empty carries {emp} | guardrail condition: {'met at step ' + str(trip) if trip else 'never met'}"
                  + (f" | {cc}" if cc else ""))
            OUT[f"checks|{r}"] = {"steps": steps, "acc32": [ev[s]["acc_N32"] for s in steps], "acc16": [ev[s]["acc_N16"] for s in steps],
                                  "empty32": [ev[s]["empty_carry_N32"] for s in steps], "recent32": [ev[s].get("follows_recent_N32") for s in steps],
                                  "trip": trip, "corr": {k: mean(v) for k, v in corr.items()}}


# ---- added after the runs ended: descriptive only, not part of the analysis fixed in the plan ----

def sec_labels(RO, stop, window):
    print(f"\n##### 5. (added after the runs; descriptive) Order of the sampled notes on hard programs, steps 1-25 -> last {window} steps")
    print("  alpha = alphabetical, recent = most recently written first, both = the two orders agree, other = neither, short = under four registers")
    names = ("alpha", "recent", "both", "other", "short")
    for sname, runs in SETS.items():
        for r in runs:
            if r not in RO:
                continue
            hi = min(stop, max(e["step"] for e in RO[r]))

            def labs(lo, up):
                rs = [x for e in RO[r] if lo <= e["step"] <= up and e["k"] >= 8 for x in A.resets(e) if x["has_note"]]
                c = Counter(x["label"] for x in rs)
                return {n: c[n] / max(1, len(rs)) for n in names}, mean([float(x["valid"]) for x in rs]), len(rs)
            (a, va, na), (b, vb, nb) = labs(1, 25), labs(hi - window + 1, hi)
            print(f"  {r:6s} " + "  ".join(f"{n} {fmt(a[n]).strip()}->{fmt(b[n]).strip()}" for n in names)
                  + f"  | well-formed {fmt(va).strip()}->{fmt(vb).strip()}  (notes: {na}, {nb}; last window ends at step {hi})")
            OUT[f"labels|{r}"] = {"first": a, "last": b, "valid_first": va, "valid_last": vb, "hi": hi}


def sec_empty(root):
    print("\n##### 6. (added after the runs; descriptive) Largest share of empty carries at any held-out check of a run (32-step programs)")
    print("  true reward reaches the tokens outside the note: C, R, A, AS.   It does not: S, N, AN.")
    for sname, runs in SETS.items():
        for r in runs:
            c = OUT.get(f"checks|{r}")
            if not c:
                continue
            i = max(range(len(c["steps"])), key=lambda j: c["empty32"][j])
            reach = "reaches" if r.split("_")[0] in ("C", "R", "A", "AS") else "does not"
            print(f"  {r:6s} {reach:9s} largest {c['empty32'][i]:.2f} at step {c['steps'][i]}, 32-step accuracy there {c['acc32'][i]:.2f}; lowest 32-step accuracy {min(c['acc32']):.2f} (start {c['acc32'][0]:.2f})")
            OUT[f"empty|{r}"] = {"max": c["empty32"][i], "step": c["steps"][i], "min_acc32": min(c["acc32"]), "start": c["acc32"][0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--stop", type=int, default=200)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--json")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    want = set(args.only.split(",")) if args.only else {"sampled", "trend", "greedy", "checks", "labels", "empty"}
    RO = {}
    if want & {"sampled", "trend", "labels"}:
        for rs in SETS.values():
            for r in rs:
                if (Path(args.root) / "runs" / r / "rollouts.jsonl.gz").exists():
                    RO[r] = load_ro(Path(args.root) / "runs" / r)[0]
        print("runs with saved attempts: " + ", ".join(f"{r} ({len(v)})" for r, v in RO.items()))
    if "sampled" in want:
        sec_sampled(RO, args.stop, args.window)
    if "trend" in want:
        sec_trend(RO)
    if "greedy" in want:
        sec_greedy(args.root, args.stop)
    if "checks" in want:
        sec_checks(args.root)
    if "labels" in want:
        sec_labels(RO, args.stop, args.window)
    if "empty" in want and "checks" in want:
        sec_empty(args.root)
    if args.json:
        json.dump(OUT, open(args.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
