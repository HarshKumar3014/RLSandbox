"""note_strategies.py - the order in which a note lists the registers. No model, no GPU.

Only the first four or five registers of a note survive the 25-token cut, so the ORDER decides what is
remembered. This file holds the ordering rules ("strategies"), and the tools to read a note back and say
which rule it followed. Nothing here imports the model or the main script.

    alpha     a, b, c, ...                                        (the course-project format)
    recent    most recently written register first, untouched registers last
    nextuse   registers in the order the upcoming program lines read them
    needed    every needed register first (the ideal note; needs working backwards from the query)
    random    a uniformly random order

`recent` uses only the trace the model has just written. `nextuse` uses only the program lines still to come.
Neither needs the interpreter's answer to "which registers still matter".
"""
from __future__ import annotations

import re

STRATEGIES = ("alpha", "recent", "nextuse", "needed", "random")
BIG = 10 ** 6


def last_write(p, t):
    """register -> the last step (1-based) among the first t steps that wrote it."""
    lw = {}
    for i, op in enumerate(p.ops[:t], 1):
        lw[op[0]] = i
    return lw


def next_use(p, t):
    """register -> how many lines ahead it is next READ, counting only reads that happen before the register
    is overwritten. A register that is overwritten first, or never read again, is absent."""
    nu, dead = {}, set()
    for i, (dst, a, sym, b) in enumerate(p.ops[t:]):
        for r in [a] + ([b] if isinstance(b, str) else []):
            if r not in nu and r not in dead:
                nu[r] = i
        if dst not in nu:
            dead.add(dst)
    if p.query not in nu and p.query not in dead:
        nu[p.query] = len(p.ops)          # the query is read at the very end
    return nu


def order(p, t, strategy, rng=None, needed=None):
    """The registers of program p in the order `strategy` lists them in a note written after step t."""
    regs = sorted(p.init)
    if strategy == "alpha":
        return regs
    if strategy == "random":
        out = regs[:]
        rng.shuffle(out)
        return out
    if strategy == "recent":
        lw = last_write(p, t)
        return sorted((r for r in regs if r in lw), key=lambda r: -lw[r]) + [r for r in regs if r not in lw]
    if strategy == "nextuse":
        nu = next_use(p, t)
        return sorted(regs, key=lambda r: nu.get(r, BIG))      # sorted() is stable: ties stay alphabetical
    if strategy == "needed":
        return sorted(needed) + [r for r in regs if r not in needed]
    raise ValueError(strategy)


def render(state, pc, regs):
    """The note text: position, then `x=NN` for every register in the given order."""
    return f"pc={pc};" + ";".join(f"{r}={state[r]:02d}" for r in regs)


def parse_mix(text):
    """'alpha:1,recent:1,nextuse:1' -> [('alpha', 1.0), ('recent', 1.0), ('nextuse', 1.0)]. Empty -> None."""
    if not text:
        return None
    mix = []
    for part in text.split(","):
        name, _, w = part.partition(":")
        if name not in STRATEGIES:
            raise ValueError(f"unknown note strategy {name!r}; choose from {STRATEGIES}")
        mix.append((name, float(w or 1)))
    return mix


def draw_order(p, t, mix, rng, needed):
    """Pick one strategy from the mix (weights as given) and return (strategy name, register order)."""
    if not mix:
        return "alpha", order(p, t, "alpha")
    name = rng.choices([n for n, _ in mix], weights=[w for _, w in mix])[0]
    return name, order(p, t, name, rng=rng, needed=needed)


_PAIR = re.compile(r"(?:^|;)([a-p])=(\d\d)(?=;|$)")


def parse(note):
    """Read a note back. Returns (pc or None, registers in the order written, complete pairs only)."""
    mt = re.match(r"pc=(\d+)(?:;|$)", note)
    return (int(mt.group(1)) if mt else None), [m.group(1) for m in _PAIR.finditer(note)]


def last_note(chunk_text):
    """The text inside the last complete <mem>...</mem> of a chunk, or None."""
    spans = re.findall(r"<mem>(.*?)</mem>", chunk_text, flags=re.S)
    return spans[-1] if spans else None


def follows(written, p, t, needed, names=("alpha", "recent", "nextuse"), n=4):
    """Which of the named strategies does a note follow? Compares the first n registers written with each
    strategy's order at this point. 'short' = fewer than n registers, 'other' = none match,
    'ambiguous' = more than one matches (rare: 0.4% of wipes for the three default names)."""
    if len(written) < n:
        return "short"
    head = written[:n]
    hits = [s for s in names if order(p, t, s, needed=needed)[:n] == head]
    return hits[0] if len(hits) == 1 else ("ambiguous" if hits else "other")


def needed_first(written, needed):
    """True if every needed register appears before every other register. None if nothing is needed."""
    if not needed:
        return None
    pos = {r: i for i, r in reversed(list(enumerate(written)))}     # first position of each register
    if any(r not in pos for r in needed):
        return False
    return max(pos[r] for r in needed) < len(needed)


def note_record(p, chunk_text, t, needed, names=("alpha", "recent", "nextuse")):
    """Everything worth knowing about the note a chunk wrote after reaching step t. Plain JSON types only."""
    note = last_note(chunk_text)
    if note is None:
        return {"has_note": False}
    pc, written = parse(note)
    k = len(p.init)
    return {"has_note": True, "note_pc": pc, "order": written,
            "dup": len(written) - len(set(written)), "missing": k - len(set(written) & set(p.init)),
            "follows": follows(written, p, t, needed, names), "needed_first": needed_first(written, needed)}
