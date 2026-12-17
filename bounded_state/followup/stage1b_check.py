"""Independent check of the stage-1b read-out (STAGE1B_PLAN.md sections 4 and 8).

    python -I s1b_verify.py RUNS_DIR LOGS_DIR EVAL8_DIR [--stop 200] [--window 50]

Different paths from stage1b_analysis.py on purpose:
  * rewards are recomputed by re-running each program (answer written == true answer), not read from "reward";
  * note order is taken two ways: this file's reading of the raw note text, and the label the training code logged;
  * the interval is this file's own paired bootstrap (5,000 resamples, another seed), plus an exact sign test.
"""
import gzip, json, math, os, random, re, sys
from collections import Counter, defaultdict

RUNS_DIR, LOGS_DIR, EV_DIR = sys.argv[1:4]
STOP = int(sys.argv[sys.argv.index("--stop") + 1]) if "--stop" in sys.argv else 200
WIN = int(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else 50

SETS = {"mixed w0": ("S_w0", ["C_w0", "N_w0", "R_w0"]), "mixed w1": ("S_w1", ["C_w1", "N_w1", "R_w1"]),
        "mixed w2": ("S_w2", ["C_w2"]), "alpha w0": ("A_w0", ["AN_w0"]), "alpha w1": ("A_w1", ["AN_w1", "AS_w1"])}

# ---------------- own interpreter and note reader ----------------
_P = {}
def prog(text):
    if text in _P:
        return _P[text]
    L = text.strip().split("\n")
    init = {m.group(1): int(m.group(2)) for m in re.finditer(r"([a-p])=(\d\d)", L[0])}
    ops = []
    for ln in L[1:-1]:
        m = re.fullmatch(r"\d+: ([a-p])=([a-p])(?:([+\-*])([a-p]|\d+))?", ln)
        assert m, ln
        d, a, s, b = m.groups()
        ops.append((d, a, s, b))
    q = re.fullmatch(r"query: ([a-p])", L[-1]).group(1)
    st, states = dict(init), [dict(init)]
    for d, a, s, b in ops:
        x = st[a]
        if s:
            y = st[b] if b.isalpha() else int(b)
            x = x + y if s == "+" else x - y if s == "-" else x * y
        st[d] = x % 100
        states.append(dict(st))
    _P[text] = (init, ops, q, states)
    return _P[text]

def truth(ep):
    init, ops, q, states = prog(ep["program"])
    return states[-1][q]

def right(ep):
    p = ep.get("pred")
    try:
        return float(p is not None and int(p) == truth(ep))
    except (TypeError, ValueError):
        return 0.0

def recent_order(init, ops, t):
    last = {}
    for i, op in enumerate(ops[:t], 1):
        last[op[0]] = i
    regs = sorted(init)
    return sorted([r for r in regs if r in last], key=lambda r: -last[r]) + [r for r in regs if r not in last]

def my_label(text, ep, t, n=4):
    """None if the chunk has no complete note; else alpha / recent / both / other / short from the first n registers."""
    spans = re.findall(r"<mem>(.*?)</mem>", text, flags=re.S)
    if not spans:
        return None
    w = re.findall(r"(?:^|;)([a-p])=\d\d(?=;|$)", spans[-1])
    if len(w) < n:
        return "short"
    init, ops, q, _ = prog(ep["program"])
    a = sorted(init)[:n] == w[:n]
    r = recent_order(init, ops, t)[:n] == w[:n]
    return "both" if a and r else "alpha" if a else "recent" if r else "other"

def scored(ep):
    """(my label, logged label) of every scored reset: the chunk moved on, and a later chunk used what it carried."""
    out = []
    for x, text in zip(ep["log"], ep["texts"]):
        if x.get("consumed") and x.get("advanced"):
            out.append((my_label(text, ep, x["cut"]), x.get("follows") if x.get("has_note") else None))
    return out

# ---------------- statistics ----------------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def boot(d, n=5000, seed=12345):
    rng = random.Random(seed)
    k = len(d)
    v = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]

def sign_p(d):
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n, k = pos + neg, min(pos, neg)
    return (pos, neg, 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))

def diff_line(a, b, pct=True):
    """a, b: per-program values (same order). Mean of a-b, own interval, sign test."""
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    if len(d) < 2:
        return "n/a"
    lo, hi = boot(d)
    m = sum(d) / len(d)
    f = 100 if pct else 1
    pos, neg, p = sign_p(d)
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{f*m:+6.2f} [{f*lo:+.2f}, {f*hi:+.2f}]{star} n={len(d)} (+{pos}/-{neg}, sign p={p:.3g})"

# ---------------- loading ----------------
def load_ro(run):
    p = os.path.join(RUNS_DIR, run, "rollouts.jsonl.gz")
    if not os.path.exists(p):
        return None
    out = []
    try:
        with gzip.open(p, "rt") as f:
            for line in f:
                out.append(json.loads(line))
    except (EOFError, json.JSONDecodeError, OSError):
        pass
    full = {s for s, n in Counter(e["step"] for e in out).items() if n == 64}
    G = defaultdict(list)
    for e in out:
        if e["step"] in full:
            G[(e["step"], e["group"])].append(e)
    return G

def load_ev(name):
    p = os.path.join(EV_DIR, name + ".jsonl")
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p)]

def load_log(run):
    p = os.path.join(LOGS_DIR, run + ".log")
    ev, steps, done = {}, [], False
    if not os.path.exists(p):
        return ev, steps, done
    for line in open(p, errors="replace"):
        if line.startswith("=== DONE"):
            done = True
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "eval" in d:
            ev[d["step"]] = d["eval"]
        elif "reward" in d:
            steps.append(d)
    return ev, steps, done

# per-program measures
def g_recent_mine(g):
    labs = [m for e in g for m, _ in scored(e) if m is not None]
    return sum(l == "recent" for l in labs) / len(labs) if labs else None
def g_recent_logged(g):
    labs = [l for e in g for _, l in scored(e) if l is not None]
    return sum(l == "recent" for l in labs) / len(labs) if labs else None
def g_lines(g):
    return mean([x["lines"] for e in g for x in e["log"] if "cut" in x])
def g_nonote(g):
    return mean([float("</mem>" not in t) for e in g for x, t in zip(e["log"], e["texts"]) if "cut" in x])
def g_acc(g):
    return mean([right(e) for e in g])

hard = lambda g: g[0]["k"] >= 8
long_ = lambda g: g[0]["N"] >= 28
MEAS = [("recent-first share, my reading of the note text", g_recent_mine, True, hard),
        ("recent-first share, label logged by the training code", g_recent_logged, True, hard),
        ("lines per chunk", g_lines, False, lambda g: True),
        ("sampled accuracy on hard programs (answers re-checked)", g_acc, True, hard),
        ("chunks ending without a complete note, 28-32 steps", g_nonote, True, long_)]

RO = {}
for ref, arms in SETS.values():
    for r in [ref] + arms:
        g = load_ro(r)
        if g:
            RO[r] = g

print("=" * 110)
print(f"A. SAMPLED ATTEMPTS, steps {STOP-WIN+1}-{STOP} (a stopped run: its own last {WIN} steps), arm minus reference on the same programs")
print("=" * 110)
for sname, (ref, arms) in SETS.items():
    if ref not in RO:
        continue
    last = {r: max(k[0] for k in RO[r]) for r in [ref] + arms if r in RO}
    print(f"\n[{sname}] last complete step: " + ", ".join(f"{r} {s}" for r, s in last.items()))
    for r in arms:
        if r not in RO:
            continue
        common = [k for k in RO[r] if k in RO[ref]]
        bad = sum(RO[r][k][0]["program"] != RO[ref][k][0]["program"] for k in common)
        wrong_reward = sum(right(e) != float(e["reward"] >= 1.0) for k in RO[r] for e in RO[r][k])
        print(f"  {r}: programs differing from {ref} at the same step: {bad} of {len(common)}; saved reward disagrees with my re-check in {wrong_reward} attempts")
    for title, fn, pct, sel in MEAS:
        print(f"  {title}")
        f = 100 if pct else 1
        for r in [ref] + arms:
            if r not in RO:
                continue
            hi = min(STOP, last[r], last[ref])
            keys = sorted(k for k in RO[r] if hi - WIN < k[0] <= hi and k in RO[ref] and sel(RO[r][k]))
            first = mean([fn(RO[r][k]) for k in RO[r] if k[0] <= 25 and sel(RO[r][k])])
            lev = mean([fn(RO[r][k]) for k in keys])
            s = f"    {r:6s} steps 1-25 {f*first:6.2f}   steps {hi-WIN+1}-{hi} {f*lev:6.2f}   own change {f*(lev-first):+6.2f}"
            if r != ref:
                s += f"   minus {ref}: " + diff_line([fn(RO[r][k]) for k in keys], [fn(RO[ref][k]) for k in keys], pct)
            print(s)

print()
print("=" * 110)
print("B. HELD-OUT CHECKS IN THE LOGS (greedy, 50 programs): guardrail condition, empty carries, shuffle correlations")
print("=" * 110)
for sname, (ref, arms) in SETS.items():
    for r in [ref] + arms:
        ev, steps, done = load_log(r)
        if not ev:
            continue
        ks = sorted(ev)
        start, low, trip = ev[ks[0]]["acc_N32"], 0, None
        for s in ks[1:]:
            low = low + 1 if ev[s]["acc_N32"] < start - 0.20 else 0
            if low >= 2 and trip is None:
                trip = s
        cn = mean([d.get("corr_note") for d in steps if d.get("corr_note") == d.get("corr_note")])
        cr = mean([d.get("corr_rest") for d in steps if d.get("corr_rest") == d.get("corr_rest")])
        print(f"  {r:6s} last step {steps[-1]['step'] if steps else 0:3d} done={done!s:5} acc32 " + " ".join(f"{100*ev[s]['acc_N32']:.0f}" for s in ks)
              + " | empty% " + " ".join(f"{100*ev[s]['empty_carry_N32']:.0f}" for s in ks)
              + f" | guardrail: {'MET at ' + str(trip) if trip else 'never'}"
              + (f" | corr note {cn:+.3f} rest {cr:+.3f}" if cn is not None else ""))

print()
print("=" * 110)
print("C. GREEDY EVALUATION, 8 seeds x 50 programs per length (answers re-checked by re-running each program)")
print("=" * 110)
def acc(ev, N, h):
    return mean([right(e) for e in ev if e["N"] == N and (e["k"] >= 8 or not h)])
def describe(name):
    ev = load_ev(name)
    if ev is None:
        return None
    n = Counter(e["N"] for e in ev)
    dis = sum(right(e) != float(e["reward"] >= 1.0) for e in ev)
    cells = " ".join(f"{N}{'h' if h else 'a'} {100*acc(ev, N, h):5.1f}" for N in (8, 16, 32) for h in (False, True))
    e32 = [e for e in ev if e["N"] == 32]
    labs = [m for e in ev if e["k"] >= 8 for m, _ in scored(e) if m is not None]
    nn = mean([float("</mem>" not in t) for e in e32 for x, t in zip(e["log"], e["texts"]) if "cut" in x])
    ln = mean([x["lines"] for e in e32 for x in e["log"] if "cut" in x])
    h12 = mean([float(len(e["texts"]) >= 12) for e in e32])
    emp = mean([float(x.get("carried_tokens", 0) == 0) for e in e32 for x in e["log"] if "cut" in x])
    rec = sum(l == "recent" for l in labs) / len(labs) if labs else float("nan")
    alp = sum(l == "alpha" for l in labs) / len(labs) if labs else float("nan")
    print(f"  {name:20s} n={dict(n)} reward!=recheck {dis} | {cells} | 32-step: lines/chunk {ln:.2f}, no note {100*nn:.1f}%, nothing carried {100*emp:.1f}%, "
          f"all 12 chunks {100*h12:.1f}% | hard notes: recent {100*rec:.1f}% alpha {100*alp:.1f}% (n={len(labs)})")
    return ev

def pair(a, b, N, h):
    xs = [(right(x), right(y)) for x, y in zip(a, b) if x["N"] == N and (x["k"] >= 8 or not h)]
    assert all(x["program"] == y["program"] for x, y in zip(a, b)), "programs differ"
    d = [x - y for x, y in xs]
    return diff_line([x for x, _ in xs], [y for _, y in xs])

names = sorted(f[:-6] for f in os.listdir(EV_DIR) if f.endswith(".jsonl")) if os.path.isdir(EV_DIR) else []
EV = {}
for nme in names:
    EV[nme] = describe(nme)

def cmp(title, a, b):
    if a in EV and b in EV and EV[a] and EV[b]:
        print(f"  {title}: {a} minus {b}")
        for N in (16, 32):
            for h in (True, False):
                print(f"      {N}{'h' if h else 'a'}: " + pair(EV[a], EV[b], N, h))

print("\n  -- arm minus shuffled control, after RL, same programs")
for w in ("0", "1", "2"):
    for arm in ("C", "N", "R"):
        cmp(f"mixed w{w}", f"{arm}_w{w}_step{STOP}", f"S_w{w}_step{STOP}")
print("\n  -- each run against its own warm-up (after minus before)")
for w in ("0", "1", "2"):
    for arm in ("C", "S", "N", "R"):
        cmp(f"mixed w{w}", f"{arm}_w{w}_step{STOP}", f"w_mix_{w}_before")
print("\n  -- alphabetical: note-only reward against all-token reward at the same step, and against the warm-up")
for a, b in (("AN_w0_step175", "A_w0_step175"), ("AN_w1_step75", "A_w1_step75"), ("AN_w0_step125", "A_w0_step125"), ("AN_w1_step25", "A_w1_step25"),
             ("AN_w0_step200", "w_alpha_0_before"), ("AN_w1_step200", "w_alpha_1_before"), ("A_w0_step175", "w_alpha_0_before"),
             ("A_w1_step75", "w_alpha_1_before"), ("AS_w1_step100", "w_alpha_1_before"), ("AS_w1_step75", "A_w1_step75")):
    cmp("alpha", a, b)
