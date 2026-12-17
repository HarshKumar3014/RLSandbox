"""bounded_state_rl.py - single-file teaching reference for the bounded-state RL project.

Every piece of the pipeline in ~400 lines, in the order you should build it:
  1 task  2 memory rules  3 per-reset metrics  4 chunked rollout
  5 frozen base + LoRA  6 supervised fine-tuning  7 evaluation  8 RL loop with weight-update measurements

    python bounded_state_rl.py selftest                                  # no GPU, no model: checks 1-4
    python bounded_state_rl.py sft  --mode learned --m 100 --out ckpt/learned
    python bounded_state_rl.py eval --mode learned --m 100 --adapter ckpt/learned
    python bounded_state_rl.py rl   --mode learned --m 25  --adapter ckpt/learned --out ckpt/learned_rl

Matched comparison (one warm-up checkpoint and one chunk-ending rule for all three memory conditions):
    python bounded_state_rl.py sft  --mode shared --out ckpt/shared
    python bounded_state_rl.py eval --mode full|tail|learned --m 25 --adapter ckpt/shared
    python bounded_state_rl.py eval --mode tail --m 100 --adapter ckpt/full --oracle    # resume from CORRECT states
    python bounded_state_rl.py rl   --mode learned --m 25 --adapter ckpt/shared --shape 0.1   # small resumption reward

Speed (step 8): episodes are generated in batches (--gen_batch, default 32; 1 = one at a time).
    python bounded_state_rl.py bench --mode learned --m 25 --adapter ckpt/shared      # tokens/s, batched vs not

It is written for reading: Hugging Face generate instead of vLLM, the gradient step one chunk at a time.
`selftest` passes. The course-project runs (warm-ups, evaluations, two rounds of RL) were made with this file.

Stage 1 of the follow-up (2026-12-15) adds, all off by default so earlier results are reproduced unchanged:
    sft  --note_mix alpha:1,recent:1,nextuse:1   # warm-up whose notes list the registers in different orders
    eval --oracle_ideal                          # resume from the ideal note (position + needed registers)
    rl   --save_rollouts                         # keep every sampled attempt in OUT/rollouts.jsonl.gz
The ordering rules live in note_strategies.py.

Stage 1b (2026-12-16, STAGE1B_PLAN.md) adds one switch, off by default:
    rl   --reward_scope all|note|rest|none       # which tokens get the attempt's true advantage; the others get a
                                                 # shuffled one (the advantage of a random attempt of the same group)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass

import note_strategies as NS

try:
    import torch
except ImportError:  # selftest works without torch
    torch = None

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REGS = "abcdefghijklmnop"

# =============================================================================
# 1. TASK: a register machine. The true state is known exactly at every step.
# =============================================================================

@dataclass
class Program:
    init: dict   # register -> starting value (0..99)
    ops: list    # (dst, a, sym, b): sym is "+", "-", "*" or None (copy); b is a register name or an int
    query: str   # the register whose final value is the answer


def sample_program(rng, N, k):
    regs = REGS[:k]
    init = {r: rng.randrange(100) for r in regs}
    ops = []
    for _ in range(N):
        dst, a = rng.choice(regs), rng.choice(regs)
        kind = rng.choice(["add_reg", "sub_reg", "add_const", "mul", "copy"])
        if kind == "add_reg":
            ops.append((dst, a, "+", rng.choice(regs)))
        elif kind == "sub_reg":
            ops.append((dst, a, "-", rng.choice(regs)))
        elif kind == "add_const":
            ops.append((dst, a, "+", rng.randint(1, 9)))
        elif kind == "mul":
            ops.append((dst, a, "*", rng.choice([2, 3])))
        else:
            ops.append((dst, a, None, None))
    late = [op[0] for op in ops[-max(1, math.ceil(N / 4)):]]
    return Program(init, ops, rng.choice(late))


def execute(p):
    """Ground truth. states[t] = registers after t steps (states[0] = init); lines[t-1] = trace line t."""
    s = dict(p.init)
    states, lines = [dict(s)], []
    for i, (dst, a, sym, b) in enumerate(p.ops, 1):
        if sym is None:
            res = s[a]
            line = f"{i}: {dst}={a}={res:02d}."
        else:
            vb = s[b] if isinstance(b, str) else b
            res = {"+": s[a] + vb, "-": s[a] - vb, "*": s[a] * vb}[sym] % 100
            vb_txt = f"{vb:02d}" if isinstance(b, str) else str(vb)
            line = f"{i}: {dst}={a}{sym}{b}={s[a]:02d}{sym}{vb_txt}={res:02d}."
        s[dst] = res
        states.append(dict(s))
        lines.append(line)
    return states, lines


def needed_after(p, t):
    """The registers a perfect memory must carry across a reset after step t.

    = registers whose current value can still affect the answer (backward liveness from the query)
      AND that were modified at some step <= t (unmodified ones can be re-read from the program text).
    This is the real minimal state. "All k registers" is only an upper bound on it.
    """
    live = {p.query}
    for dst, a, sym, b in reversed(p.ops[t:]):
        if dst in live:
            live.discard(dst)
            live.add(a)
            if isinstance(b, str):
                live.add(b)
    dirty = {op[0] for op in p.ops[:t]}
    return live & dirty


def dump(state, pc):
    return f"pc={pc};" + ";".join(f"{r}={v:02d}" for r, v in sorted(state.items()))


def render_program(p):
    head = "init: " + " ".join(f"{r}={v:02d}" for r, v in p.init.items())
    body = "\n".join(f"{i}: {d}={a}" + ("" if s is None else f"{s}{b}") for i, (d, a, s, b) in enumerate(p.ops, 1))
    return f"{head}\n{body}\nquery: {p.query}"


def render_prompt(p, state=""):
    return f"Program:\n{render_program(p)}\nState:{' ' + state if state else ''}\nTrace:\n"


# =============================================================================
# 2. MEMORY RULES: what survives a context reset. This function IS the experiment.
# =============================================================================

def carry(mode, tok, gen_ids, m):
    ids = [t for t in gen_ids if t not in tok.all_special_ids]
    if mode == "tail":      # keep the LAST m tokens of the chunk, whatever they are
        return tok.decode(ids[-m:]) if m > 0 else ""
    if mode == "learned":   # keep the FIRST m tokens of the last <mem>...</mem> the model wrote
        spans = re.findall(r"<mem>(.*?)</mem>", tok.decode(ids), flags=re.S)
        if not spans:
            return ""
        return tok.decode(tok.encode(spans[-1], add_special_tokens=False)[:m])
    raise ValueError(mode)


def oracle_carry(mode, tok, states, gold, t, m, with_note, p=None, ideal=False):
    """The carried text a PERFECT memory would produce after step t. Used by `eval --oracle` to ask:
    given a correct state, can the model pick up where it left off? (No memory mechanism is tested.)"""
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    # ideal=True (eval --oracle_ideal): the needed registers come first, so they survive the cut whenever they fit.
    note = NS.render(states[t], t + 1, NS.order(p, t, "needed", needed=needed_after(p, t))) if ideal else dump(states[t], t + 1)
    if mode == "learned":
        return tok.decode(enc(note)[:m])
    text = "".join(line + "\n" for line in gold[:t]) + (f"<mem>{note}</mem>" if with_note else "")
    return tok.decode(enc(text)[-m:]) if m > 0 else ""


# =============================================================================
# 3. PER-RESET METRICS: what did the carried text preserve?
# =============================================================================

LINE = re.compile(r"^(\d+): [^\n]*\.$", re.M)                      # a complete trace line
_PAIR = re.compile(r"(?:^|;)([a-p])=(\d\d)(?=;|$)|^\d+: ([a-p])=[^\n]*=(\d\d)\.$", re.M)


def recover_registers(text):
    """Register values a reader could recover from `text`: `x=NN` pairs from a dump, or the result of
    a complete trace line. Later mentions win. Values cut in half by truncation do not count."""
    found = {}
    for mt in _PAIR.finditer(text):
        reg, val = (mt.group(1), mt.group(2)) if mt.group(1) else (mt.group(3), mt.group(4))
        found[reg] = int(val)
    return found


def boundary_metrics(p, states, carried, t):
    got, truth, need = recover_registers(carried), states[t], needed_after(p, t)
    pc_ok = bool(re.search(rf"pc={t + 1}(;|$)", carried) or re.search(rf"(^|\n)({t}|{t + 1}): ", carried))
    return {
        "step": t,
        "pc_ok": float(pc_ok),                                                   # does it know where it is?
        "fid_all": sum(got.get(r) == v for r, v in truth.items()) / len(truth),  # all k registers
        "fid_needed": (sum(got.get(r) == truth[r] for r in need) / len(need)) if need else 1.0,
        "n_needed": len(need),
    }


# =============================================================================
# 4. CHUNKED ROLLOUT: generate C tokens, reset the context, repeat.
#    gen_batch(list of prompt_ids, max_new, sample, stop_strings) -> list of generated token ids
#    (one list per prompt, EOS included if emitted)
# =============================================================================

def episode(tok, p, mode, m=100, C=192, max_chunks=12, oracle=False):
    """One episode. A chunk ends the same way in every mode: at `</mem>`, at end-of-text, or after C tokens.
    The modes differ ONLY in what is carried into the next chunk (see `carry`).

    This is a GENERATOR: at `yield` it hands out the next prompt and pauses until somebody sends back the
    tokens the model generated for it. That lets `rollouts` below pause many episodes at the same point and
    ask the model for all their next chunks in ONE batched call (step 8: this is where the speed comes from)."""
    states, gold = execute(p)
    special = set(tok.all_special_ids)
    base = tok.encode(render_prompt(p), add_special_tokens=False)
    chunks, texts, log = [], [], []
    carried, pred, t, expect, cut_in_line = "", None, 0, None, False
    max_cut = 0                                     # the furthest line reached at any earlier reset
    for j in range(max_chunks):
        if mode == "full":   # no reset: everything written so far stays in context
            prompt_ids = base + [x for _, g in chunks for x in g if x not in special]
        else:                # reset: program + carried state only
            prompt_ids = tok.encode(render_prompt(p, carried), add_special_tokens=False)
        gen = yield prompt_ids                      # pause here until the generated tokens are sent in
        if log and "pc_ok" in log[-1]:
            log[-1]["consumed"] = True              # the state carried out of the previous chunk was really used
        text = tok.decode([x for x in gen if x not in special])
        chunks.append((prompt_ids, gen))
        texts.append(text)

        # If the previous chunk stopped in the middle of a line, this chunk begins with the rest of that line
        # (it can look like a line of its own: "1" | "2: b=b=45."). Do not parse it.
        skip = (text.find("\n") + 1 or len(text)) if cut_in_line else 0
        matches = list(LINE.finditer(text, skip))
        written = [(int(mt.group(1)), mt.group(0)) for mt in matches]
        valid = [(n, ln) for n, ln in written if 1 <= n <= len(gold)]
        rec = {"chunk": j, "lines": len(written),
               "line_acc": (sum(ln == gold[n - 1] for n, ln in valid) / len(written)) if written else 0.0,
               "progressed": float(bool(valid) and valid[-1][0] > t)}
        if j and mode != "full":
            rec["redone"] = sum(n <= t for n, _ in written)                 # lines written again after the reset
        if expect is not None:   # this chunk follows a reset: did it resume at the right line, correctly?
            if expect > len(gold):
                rec["resume_ok"] = float(not written)                       # nothing left to write but the answer
            else:
                rec["resume_ok"] = float(bool(written) and written[0] == (expect, gold[expect - 1]))
        if valid:
            t = valid[-1][0]
        finished = any(x in special for x in gen)   # the model emitted EOS: it thinks it is done
        if finished:
            # Parse the answer only once the model has stopped, and include what was in context before this
            # chunk, so an `Answer:` split across a chunk boundary (`Answer:` | ` 75`) is still credited.
            ans = re.findall(r"Answer: (\d{1,2})", "".join(texts) if mode == "full" else carried + text)
            pred = int(ans[-1]) if ans else None
        rest = text[matches[-1].end():] if matches else text[skip:]        # what follows the last complete line
        cut_in_note = "<mem>" in rest and "</mem>" not in rest
        cut_in_line = bool(re.sub(r"<mem>.*?</mem>", "", rest, flags=re.S).strip())
        if mode != "full" and not finished:
            if oracle:
                carried = oracle_carry(mode, tok, states, gold, t, m, "<mem>" in text, p, oracle == "ideal")
                expect, cut_in_line = t + 1, False                          # the oracle state ends on a line boundary
            else:
                carried = carry(mode, tok, gen, m)
                # a chunk cut in the middle of line t+1 is finished by the next chunk, whose first COMPLETE line is t+2
                expect = None if cut_in_note else t + (2 if cut_in_line else 1)
            rec.update(boundary_metrics(p, states, carried, t))
            rec["carried_tokens"] = len(tok.encode(carried, add_special_tokens=False))
            # What the note looked like (stage 1). A reset is only worth scoring if the model had moved on
            # ("advanced") and a later chunk really started from it ("consumed", set at the top of the loop).
            need = needed_after(p, t)
            rec.update({"cut": t, "advanced": t > max_cut, "consumed": False, "needed": sorted(need), "carried": carried})
            rec.update(NS.note_record(p, text, t, need))
            max_cut = max(max_cut, t)
        log.append(rec)
        if finished:
            break
    reward = float(pred is not None and pred == states[-1][p.query])
    resumes = [x["resume_ok"] for x in log if "resume_ok" in x]
    out = {"chunks": chunks, "texts": texts, "log": log, "pred": pred, "reward": reward,
           "resume_score": sum(resumes) / len(resumes) if resumes else 0.0,
           "resets": len(chunks) - 1, "N": len(gold), "k": len(p.init)}
    out["failure"] = classify_failure(out)
    return out


def rollouts(gen_batch, tok, programs, mode, m=100, C=192, max_chunks=12, sample=False, oracle=False, batch=32):
    """Run one episode per program, generating the next chunk of up to `batch` episodes per model call.
    Returns the results in the same order as `programs`. Episodes that finish drop out of later rounds."""
    eps = [episode(tok, p, mode, m, C, max_chunks, oracle) for p in programs]
    prompts = [next(e) for e in eps]                      # each episode's first prompt
    results = [None] * len(eps)
    live = list(range(len(eps)))
    while live:
        live.sort(key=lambda i: len(prompts[i]))          # similar lengths together = less padding
        for a in range(0, len(live), batch):
            idx = live[a:a + batch]
            gens = gen_batch([prompts[i] for i in idx], C, sample, ["</mem>"])
            for i, gen in zip(idx, gens):
                try:
                    prompts[i] = eps[i].send(gen)         # the episode processes the chunk, hands out its next prompt
                except StopIteration as done:             # ... or ends: a generator's return value arrives this way
                    results[i] = done.value
        live = [i for i in live if results[i] is None]
    return results


def rollout(gen_fn, tok, p, mode, m=100, C=192, max_chunks=12, sample=False, oracle=False):
    """A single episode with a one-prompt-at-a-time gen_fn (used by selftest)."""
    one = lambda prompts, C_, s, stop: [gen_fn(q, C_, s, stop) for q in prompts]
    return rollouts(one, tok, [p], mode, m, C, max_chunks, sample, oracle)[0]


def trim_generation(tok, row, stop, eos_ids):
    """In a batch every row is generated to the same length: a row that stopped early is filled up with
    padding. Cut the row back to where it really ended: just after the first stop string, or after EOS."""
    end = next((i for i, x in enumerate(row) if x in eos_ids), None)
    body = row if end is None else row[:end]
    hit = lambda ids: any(st in tok.decode(ids) for st in stop or [])
    if hit(body):                                         # shortest prefix that contains the stop string
        lo, hi = 1, len(body)
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if hit(body[:mid]) else (mid + 1, hi)
        return body[:lo]
    return row if end is None else row[:end + 1]


def classify_failure(r):
    """Why did this episode fail? Look for the FIRST reset where something went wrong.
      bad_state             - the carried text had lost the position or a register that was still needed
      good_state_bad_resume - the carried text was sufficient, but the next chunk did not continue at the right line
      other                 - no reset went wrong: arithmetic slip, never finished, missing or wrong answer"""
    if r["reward"] == 1.0:
        return "correct"
    for before, after in zip(r["log"], r["log"][1:]):
        if "pc_ok" in before and (before["pc_ok"] < 1 or before["fid_needed"] < 1):
            return "bad_state"
        if after.get("resume_ok") == 0.0:
            return "good_state_bad_resume"
    return "other"


def reset_report(rollouts):
    """Performance as a function of how many resets the model has been through."""
    print(f"{'chunk':>5} {'n':>5} {'line_acc':>9} {'progressed':>10} {'pc_ok':>6} {'fid_needed':>10} {'fid_all':>8} {'carried_tok':>11} {'resume_ok':>9}")
    for j in range(max(len(r["log"]) for r in rollouts)):
        recs = [r["log"][j] for r in rollouts if len(r["log"]) > j]
        mean = lambda key: (lambda v: sum(v) / len(v) if v else float("nan"))([x[key] for x in recs if key in x])
        print(f"{j:>5} {len(recs):>5} {mean('line_acc'):>9.3f} {mean('progressed'):>10.3f} {mean('pc_ok'):>6.3f} "
              f"{mean('fid_needed'):>10.3f} {mean('fid_all'):>8.3f} {mean('carried_tokens'):>11.1f} {mean('resume_ok'):>9.3f}")
    print("  (carried-state columns describe the reset AFTER the chunk; resume_ok describes the reset BEFORE it)")
    print("\nfinal-answer accuracy by number of resets survived:")
    for n in sorted({r["resets"] for r in rollouts}):
        sub = [r["reward"] for r in rollouts if r["resets"] == n]
        print(f"  {n:>2} resets: {sum(sub) / len(sub):.3f}  (n={len(sub)})")
    print(f"overall: {sum(r['reward'] for r in rollouts) / len(rollouts):.3f}")
    print("\noutcome breakdown (first reset that went wrong):")
    for kind in ("correct", "bad_state", "good_state_bad_resume", "other"):
        n = sum(r["failure"] == kind for r in rollouts)
        print(f"  {kind:<22} {n:>4}  {n / len(rollouts):.0%}")


# =============================================================================
# 5. MODEL: frozen base + LoRA adapter
# =============================================================================

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_R, LORA_ALPHA = 16, 32


class LoRALinearFromScratch(torch.nn.Module if torch else object):
    """What PEFT does to each targeted layer, written out. Not used below; read it once.

        y = W x + (alpha / r) * B (A x)       W frozen, A and B trained
    B starts at zero, so at step 0 the adapted model is exactly the base model.
    """

    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)                                    # freeze W
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features) * 0.01)      # r x in
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))            # out x r
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def load_policy(adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    for prm in base.parameters():          # freeze every base weight (PEFT also does this for you)
        prm.requires_grad_(False)
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                                target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()     # expect roughly 1-2% trainable
    return model.to(device), tok


def trainable(model):
    return [q for q in model.parameters() if q.requires_grad]


def device_of(model):
    return next(model.parameters()).device


def completion_logprobs(model, prompt_ids, gen_ids):
    """log pi(token) for each generated token given everything before it. Gradients flow into LoRA only."""
    dev = device_of(model)
    ids = torch.tensor([prompt_ids + gen_ids], device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = model(input_ids=ids[:, :-1]).logits
    logits = logits[0, len(prompt_ids) - 1:].float()     # positions that predict the generated tokens
    target = ids[0, len(prompt_ids):]
    return torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)


def chunk_logits(model, items):
    """Next-token logits at every generated position of several (prompt_ids, gen_ids) chunks, in ONE forward pass.
    Returns (logits [T, vocab], targets [T], owner [T]) with the chunks' tokens laid end to end; owner[i] says
    which chunk token i belongs to. Chunks are padded on the RIGHT here (a causal model never looks rightwards, so
    padding after the text changes nothing), and the big vocabulary projection is applied only where it is needed."""
    dev = device_of(model)
    width = max(len(pi) + len(gi) for pi, gi in items)
    ids = torch.zeros((len(items), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    rows, cols, targets, owner = [], [], [], []
    for b, (pi, gi) in enumerate(items):
        ids[b, :len(pi) + len(gi)] = torch.tensor(pi + gi)
        mask[b, :len(pi) + len(gi)] = 1
        rows += [b] * len(gi)
        cols += range(len(pi) - 1, len(pi) + len(gi) - 1)     # the position BEFORE each generated token predicts it
        targets += gi
        owner += [b] * len(gi)
    lm = model.base_model.model                                # the language model with the LoRA layers inside it
    # Full precision on purpose. In half precision (bfloat16) a padded batch gave NaN gradients about once in
    # 25 batches on the GPU (2026-12-14), with a perfectly finite loss; the same batch in full precision is fine.
    hidden = lm.model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).last_hidden_state
    logits = lm.lm_head(hidden[rows, cols])
    return logits.float(), torch.tensor(targets, device=dev), torch.tensor(owner, device=dev)


GEN_BF16 = False     # --gen_bf16: generate in half precision on the GPU (faster; rounding differs slightly)


def hf_generate(model, tok, prompts, max_new, sample, stop=None):
    """Generate a continuation for every prompt in the list with one batched call.
    Prompts have different lengths, so shorter ones are padded ON THE LEFT (the new tokens must come right
    after the real prompt) and the attention mask tells the model to ignore the padding."""
    # Qwen's shipped generation_config sets top_k=20, top_p=0.8, temperature=0.7, repetition_penalty=1.05.
    # Override all of them: in RL the sampling distribution must be the same pi you compute log-probs for.
    kw = dict(max_new_tokens=max_new, do_sample=sample, pad_token_id=tok.eos_token_id, repetition_penalty=1.0)
    kw.update(dict(temperature=1.0, top_p=1.0, top_k=0) if sample else dict(temperature=None, top_p=None, top_k=None))
    if stop:
        kw.update(stop_strings=stop, tokenizer=tok)
    dev, width = device_of(model), max(len(q) for q in prompts)
    ids = torch.full((len(prompts), width), tok.eos_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, q in enumerate(prompts):
        ids[i, width - len(q):] = torch.tensor(q)
        mask[i, width - len(q):] = 1
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=GEN_BF16 and dev.type == "cuda"):
        out = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), **kw)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    return [trim_generation(tok, row, stop, eos_ids) for row in out[:, width:].tolist()]


# =============================================================================
# 6. SUPERVISED FINE-TUNING (warm-up), including RESUMPTION examples
# =============================================================================

def sft_example(rng, tok, p, mode, m, note_mix=None, order_rng=None):
    """(prompt_ids, completion_ids). Half of the tail/learned examples start from a non-empty State,
    built with the same rule the environment uses, so the model has seen a reset before RL starts."""
    states, gold = execute(p)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    eos = [tok.eos_token_id]
    answer = f"Answer: {states[-1][p.query]:02d}"
    if mode == "shared":
        # ONE warm-up for all three memory conditions. Every chunk is "4-6 lines, then <mem>note</mem>" (the last
        # chunk ends with the answer instead). The same chunk is shown from the point of view of each condition:
        # full = everything so far in context, tail = last mm tokens of the previous chunk in State,
        # learned = first mm tokens of the previous note in State.
        cuts = [0]
        while cuts[-1] < len(gold):
            cuts.append(min(len(gold), cuts[-1] + rng.randint(4, 6)))
        # --note_mix: the register order of each note is drawn from a mix of strategies (note_strategies.py).
        # The draw uses its own random stream, so the programs, cuts and views are the same with or without it,
        # and the note written after step b is the same text wherever it appears in this example.
        notes = {}

        def note(b):
            if b not in notes:
                regs = NS.draw_order(p, b, note_mix, order_rng, needed_after(p, b))[1] if note_mix else sorted(states[b])
                notes[b] = NS.render(states[b], b + 1, regs)
            return notes[b]

        piece = lambda a, b: "\n".join(gold[a:b]) + "\n" + (answer if b == len(gold) else f"<mem>{note(b)}</mem>")
        i = rng.randrange(len(cuts) - 1)                               # train on chunk i
        t, j = cuts[i], cuts[i + 1]
        comp = enc(piece(t, j)) + (eos if j == len(gold) else [])
        view = rng.choice(["full", "tail", "learned"]) if i else "start"
        mm = rng.choice([25, 50, 100])
        if view == "full":
            return enc(render_prompt(p)) + [x for a, b in zip(cuts[:i], cuts[1:i + 1]) for x in enc(piece(a, b))], comp
        if view == "tail":
            return enc(render_prompt(p, tok.decode(enc(piece(cuts[i - 1], t))[-mm:]))), comp
        if view == "learned":
            return enc(render_prompt(p, tok.decode(enc(note(t))[:mm]))), comp
        return enc(render_prompt(p)), comp
    if mode == "learned":
        t = rng.choice([0, rng.randrange(len(gold))])                 # resume after step t (0 = fresh start)
        state = tok.decode(enc(dump(states[t], t + 1))[:m]) if t else ""
        j = min(len(gold), t + rng.randint(3, 6))                     # write a few lines, then dump or answer
        body = "\n".join(gold[t:j]) + "\n"
        if j == len(gold):
            return enc(render_prompt(p, state)), enc(body + answer) + eos
        return enc(render_prompt(p, state)), enc(body + f"<mem>{dump(states[j], j + 1)}</mem>")
    full = enc("\n".join(gold) + "\n" + answer) + eos
    if mode == "full" or rng.random() < 0.5:
        return enc(render_prompt(p)), full
    c = rng.randrange(1, len(full) - 1)                               # tail: cut anywhere, even mid-line
    return enc(render_prompt(p, tok.decode(full[max(0, c - m):c]))), full[c:]


def write_manifest(out, args):
    """Record what produced a run: arguments, library versions, and a fingerprint of the code. Never overwrites."""
    os.makedirs(out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))

    def sha(name):
        with open(os.path.join(here, name), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    def version(pkg):
        try:
            from importlib.metadata import version as v
            return v(pkg)
        except Exception:
            return None

    info = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "python": sys.version.split()[0],
            "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "peft")},
            "code": {name: sha(name) for name in ("bounded_state_rl.py", "note_strategies.py")}}
    path = os.path.join(out, "manifest.json")
    if os.path.exists(path):
        path = os.path.join(out, f"manifest_{int(time.time())}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


def run_sft(args):
    torch.manual_seed(args.seed)                       # the adapter's starting weights (was unseeded before stage 1)
    model, tok = load_policy()
    rng = random.Random(args.seed)
    note_mix = NS.parse_mix(args.note_mix)
    order_rng = random.Random(1_000_003 * (args.seed + 1))   # its own stream: it never moves the program stream
    write_manifest(args.out, args)
    opt = torch.optim.AdamW(trainable(model), lr=2e-4, weight_decay=0.0)
    model.train()
    for step in range(1, args.steps + 1):
        total = 0.0
        for _ in range(args.batch):                                   # gradient accumulation = batch
            p = sample_program(rng, rng.randint(4, 32), rng.choice([4, 8, 16]))
            prompt_ids, comp_ids = sft_example(rng, tok, p, args.mode, args.m, note_mix, order_rng)
            loss = -completion_logprobs(model, prompt_ids, comp_ids).mean() / args.batch   # cross-entropy on the completion only
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(trainable(model), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(json.dumps({"step": step, "sft_loss": round(total, 4)}), flush=True)
    model.save_pretrained(args.out)


# =============================================================================
# 7. EVALUATION: greedy rollouts on held-out programs, reported per reset
# =============================================================================

def run_eval(args):
    model, tok = load_policy(args.adapter)
    model.eval()
    gen_batch = lambda prompts, C, s, stop: hf_generate(model, tok, prompts, C, s, stop)
    rng = random.Random(10_000 + args.seed)                           # different seed from training = held-out
    oracle = "ideal" if args.oracle_ideal else args.oracle
    for N in (8, 16, 32):
        progs = [sample_program(rng, N, rng.choice([4, 8, 16])) for _ in range(args.n)]
        print(f"\n===== mode={args.mode} m={args.m} N={N}{' ORACLE STATE' if oracle else ''}{' (ideal note)' if oracle == 'ideal' else ''} =====", flush=True)
        t0 = time.perf_counter()
        ros = rollouts(gen_batch, tok, progs, args.mode, args.m, oracle=oracle, batch=args.gen_batch)
        n_tok, dt = sum(len(g) for r in ros for _, g in r["chunks"]), time.perf_counter() - t0
        reset_report(ros)
        print(f"speed: {n_tok} tokens in {dt:.0f} s = {n_tok / dt:.0f} tokens/s (gen_batch={args.gen_batch})", flush=True)
        if args.transcripts:                                          # read these: numbers alone hide the cause
            with open(args.transcripts, "a", encoding="utf-8") as f:
                for p, r in zip(progs, ros):
                    f.write(json.dumps({"mode": args.mode, "m": args.m, "N": N, "k": len(p.init), "oracle": oracle,
                                        "program": render_program(p), "gold_answer": execute(p)[0][-1][p.query],
                                        "texts": r["texts"], "pred": r["pred"], "reward": r["reward"],
                                        "failure": r["failure"], "log": r["log"]}) + "\n")


# =============================================================================
# 8. RL: GRPO-style policy gradient, with measurements of what each update did to the weights
# =============================================================================

def snapshot(model):
    return {n: q.detach().clone() for n, q in model.named_parameters() if q.requires_grad}


def lora_products(params):
    """module name -> B @ A, the low-rank matrix that is added to that module's frozen weight."""
    return {n.split(".lora_A.")[0]: params[n.replace(".lora_A.", ".lora_B.")].float() @ a.float()
            for n, a in params.items() if ".lora_A." in n}


# ---- stage 1b (rl --reward_scope): which tokens does the reward reach? ----
_PIECE = {}                                  # (tokenizer, token id) -> its text, so each token is decoded once
_MASK_SHOWN = []                             # filled once the run has logged its one example of the note mask


def note_mask(tok, gen):
    """One flag per generated token: True if the token lies AFTER the opening <mem> tag of the chunk's note.
    The tag's own tokens are False: choosing "<" at the end of a line IS the decision to stop and write a note, and
    that belongs to the rest of the behaviour, not to what the note says. A chunk without a note is all False.
    (A chunk stops at the first </mem>, so the first <mem> is the note that `carry` reads.)"""
    pieces = []
    for x in gen:
        key = (id(tok), x)
        if key not in _PIECE:
            _PIECE[key] = tok.decode([x])
        pieces.append(_PIECE[key])
    k = "".join(pieces).find("<mem>")
    if k < 0:
        return [False] * len(gen)
    end, pos, out = k + len("<mem>"), 0, []
    for s in pieces:
        out.append(pos >= end)
        pos += len(s)
    return out


def shuffled(adv, rng):
    """adv: [groups, G] advantages. Returns the same numbers with every row in a uniformly random order, so each
    attempt gets the advantage of a randomly chosen attempt of its own group (possibly its own: a forced swap would
    make the two negatively related). Every row keeps its values, so the size of the update is unchanged; a row sums
    to zero, so the expected product of an attempt's true and shuffled advantage is exactly zero."""
    return torch.stack([row[torch.tensor(rng.sample(range(len(row)), len(row)))] for row in adv])


def token_advantages(a_true, a_shuf, in_note, scope):
    """The advantage each generated token is trained with: the attempt's true advantage where the reward is allowed
    to reach, the shuffled one everywhere else. scope 'note' = true inside the note, 'rest' = true outside it,
    'none' = shuffled everywhere."""
    true_here = in_note if scope == "note" else ~in_note if scope == "rest" else torch.zeros_like(in_note)
    return torch.where(true_here, a_true, a_shuf)


def grpo_step(model, tok, opt, programs, mode, m, G=8, shape=0.0, gen_batch=64, ref=None, kl=0.0, learn_batch=8, sink=None,
              scope="all", shuffle_rng=None):
    # ---- (a) act: G sampled rollouts per program, no gradients ----
    model.eval()
    t0 = time.perf_counter()
    gen = lambda prompts, C, s, stop: hf_generate(model, tok, prompts, C, s, stop)
    flat = rollouts(gen, tok, [p for p in programs for _ in range(G)], mode, m, sample=True, batch=gen_batch)
    groups = [flat[i * G:(i + 1) * G] for i in range(len(programs))]     # back into one group per program
    if sink:                                 # rl --save_rollouts: keep every sampled attempt (reward code is untouched)
        sink(programs, groups)
    t_act = time.perf_counter() - t0
    gen_tokens = sum(len(gi) for ro in flat for _, gi in ro["chunks"])

    # ---- (b) score: advantage = reward minus the mean reward of the same program's group ----
    # Reward = 1 for the right final answer. Optional shaping (--shape, keep it well below 1): + shape * the fraction
    # of resets after which the next chunk continued at the right line with a correct line. It rewards the BEHAVIOUR
    # of resuming, and says nothing about what the carried text must look like.
    final = torch.tensor([[ro["reward"] for ro in g] for g in groups])
    R = final + shape * torch.tensor([[ro["resume_score"] for ro in g] for g in groups])
    adv = R - R.mean(1, keepdim=True)        # no division by std (Dr. GRPO); a group of identical rewards gives 0
    extra = None                             # scope 'all' (every run before stage 1b): nothing below changes
    if scope != "all":                       # stage 1b: per chunk, the attempt's SHUFFLED advantage and its note mask
        extra = {id(gi): (s.item(), note_mask(tok, gi)) for g, row in zip(groups, shuffled(adv, shuffle_rng))
                 for ro, s in zip(g, row) for _, gi in ro["chunks"] if gi}
        if not _MASK_SHOWN:                  # once per run, in the log: the end of one sampled chunk, token by token,
            _MASK_SHOWN.append(True)         # with 1 where the token counts as "note" (checked on the real token ids)
            ex = next((gi for g in groups for ro in g for _, gi in ro["chunks"] if gi and any(extra[id(gi)][1])), None)
            if ex is not None:
                print(json.dumps({"mask_example": [[tok.decode([x]), int(f)] for x, f in zip(ex, extra[id(ex)][1])][-36:]}), flush=True)
    tally = []                               # stage 1b: (true advantage, advantage used, inside a note) per token
    stats = {"reward": final.mean().item(), "shaped_reward": R.mean().item(),
             "resume_score": sum(ro["resume_score"] for g in groups for ro in g) / R.numel(),
             "groups_with_signal": (R.std(1) > 0).float().mean().item(),
             "mean_resets": sum(ro["resets"] for g in groups for ro in g) / R.numel(),
             "t_act": round(t_act, 1), "gen_tok_per_s": round(gen_tokens / t_act)}   # time spent generating
    train = [(pi, gi, a.item()) for g, row in zip(groups, adv) for ro, a in zip(g, row) if a != 0
             for pi, gi in ro["chunks"] if gi]
    if not train:                            # every group all-right or all-wrong: there is nothing to learn from
        return {**stats, "skipped": True}

    # ---- (c) learn: raise log-prob of chunks from better-than-average rollouts, lower the others ----
    # Optional (--kl): also pay a small price for moving away from the warm-up policy `ref`. At every generated
    # position, KL(pi || pi_ref) compares the two models' full next-token distributions. It does not say what a
    # note should contain; it only makes abandoning the warm-up behaviour wholesale cost something.
    t0 = time.perf_counter()
    train.sort(key=lambda x: len(x[0]) + len(x[1]))      # similar lengths together = less padding
    n_tok = sum(len(gi) for _, gi, _ in train)
    before = snapshot(model)
    old_lp, kl_sum, bad = [None] * len(train), 0.0, []
    opt.zero_grad(set_to_none=True)
    for a0 in range(0, len(train), learn_batch):
        part = train[a0:a0 + learn_batch]
        logits, target, owner = chunk_logits(model, [(pi, gi) for pi, gi, _ in part])
        logp = torch.log_softmax(logits, -1)
        lp = logp.gather(-1, target[:, None]).squeeze(-1)                      # log pi(token) for every generated token
        adv_tok = torch.tensor([a for _, _, a in part], device=lp.device)[owner]
        if extra is not None:                # stage 1b: true advantage inside the scope, shuffled outside it
            sh_tok = torch.tensor([extra[id(gi)][0] for _, gi, _ in part], device=lp.device)[owner]
            in_note = torch.tensor([f for _, gi, _ in part for f in extra[id(gi)][1]], dtype=torch.bool, device=lp.device)
            used = token_advantages(adv_tok, sh_tok, in_note, scope)
            tally.append((adv_tok.cpu(), used.cpu(), in_note.cpu()))
            adv_tok = used
        loss = -(adv_tok * lp).sum() / n_tok
        if ref is not None:
            with torch.no_grad():
                ref_logp = torch.log_softmax(chunk_logits(ref, [(pi, gi) for pi, gi, _ in part])[0], -1)
            kl_tok = (logp.exp() * (logp - ref_logp)).sum(-1)                  # KL at each position
            loss = loss + kl * kl_tok.sum() / n_tok
            kl_sum += kl_tok.sum().item()
        if not torch.isfinite(loss):                     # never let one broken batch poison the weights: skip and report it
            bad.append({"batch": a0 // learn_batch, "longest": max(len(pi) + len(gi) for pi, gi, _ in part),
                        "logits_finite": bool(torch.isfinite(logits).all()),
                        "ref_finite": bool(torch.isfinite(ref_logp).all()) if ref is not None else None,
                        "min_logp": float(logp.min())})
            continue
        loss.backward()                                  # gradients accumulate over the batches
        for b in range(len(part)):
            old_lp[a0 + b] = lp[owner == b].detach()
    if bad:
        stats["nonfinite_batches"] = bad
    if tally:                                # stage 1b: proof, in every step's log line, of what the update used
        t_, u_, n_ = (torch.cat(v) for v in zip(*tally))
        corr = lambda x, y: (float(torch.corrcoef(torch.stack([x, y]))[0, 1])
                             if len(x) > 1 and x.std() > 0 and y.std() > 0 else float("nan"))
        stats.update({"scope": scope, "note_tokens": int(n_.sum()), "rest_tokens": int((~n_).sum()),
                      "corr_note": corr(t_[n_], u_[n_]),     # 1 where the reward reaches, about 0 where it is shuffled
                      "corr_rest": corr(t_[~n_], u_[~n_])})
    train = [x for x, o in zip(train, old_lp) if o is not None]
    old_lp = [o for o in old_lp if o is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable(model), 1.0).item()   # norm BEFORE clipping
    if not math.isfinite(grad_norm):                     # a NaN gradient would wreck every weight: drop this update
        opt.zero_grad(set_to_none=True)
        return {**stats, "skipped": True, "nan_grad": True}
    opt.step()
    t_learn = time.perf_counter() - t0

    # ---- (d) measure the update ----
    after = snapshot(model)
    upd = math.sqrt(sum((after[n] - before[n]).pow(2).sum().item() for n in after))
    size = math.sqrt(sum(before[n].pow(2).sum().item() for n in before))
    scale = LORA_ALPHA / LORA_R
    pb, pa = lora_products(before), lora_products(after)
    dW = {k: (scale * (pa[k] - pb[k])).norm().item() / model.get_submodule(k).base_layer.weight.norm().item() for k in pa}
    top = sorted(dW, key=dW.get, reverse=True)[:3]
    kl, d_pos, d_neg = [], [], []
    with torch.no_grad():                                # re-score a sample of the same tokens with the new weights
        pick = random.sample(range(len(train)), min(48, len(train)))
        for a0 in range(0, len(pick), learn_batch):
            part = pick[a0:a0 + learn_batch]
            logits, target, owner = chunk_logits(model, [train[i][:2] for i in part])
            new_lp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
            for b, i in enumerate(part):
                d = new_lp[owner == b] - old_lp[i]
                kl.append(-d.mean().item())
                (d_pos if train[i][2] > 0 else d_neg).append(d.mean().item())
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    stats.update({
        "skipped": False, "train_tokens": n_tok, "t_learn": round(t_learn, 1),   # time spent on the gradient step
        "grad_norm": grad_norm,                          # > 1.0 means the step was clipped
        "update_norm": upd,                              # ||theta_new - theta_old|| over LoRA params
        "rel_update": upd / size,                        # healthy: ~1e-3. ~1e-1: too big. ~1e-6: nothing is happening
        "dW_over_W_max": max(dW.values()),               # effective weight change relative to the frozen weight
        "most_changed": [k.split("model.")[-1] for k in top],
        "approx_kl": mean(kl),                           # how far the policy moved on its own samples; > ~0.05 is a big step
        "dlogp_good": mean(d_pos),                       # should be > 0: good rollouts became more likely
        "dlogp_bad": mean(d_neg),                        # should be < 0: bad rollouts became less likely
    })
    if ref is not None:
        stats["kl_ref"] = kl_sum / n_tok                 # average distance from the warm-up policy, per token
    if torch.cuda.is_available():
        stats["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)   # peak so far in this process
    return stats


def heldout_eval(model, tok, mode, m, n, gen_batch):
    """Greedy accuracy on a FIXED set of programs the training never samples (same set for every run and seed),
    so curves from different runs can be compared point by point."""
    model.eval()
    gen = lambda prompts, C, s, stop: hf_generate(model, tok, prompts, C, s, stop)
    rng = random.Random(30_000)
    out = {}
    for N in (8, 16, 32):
        progs = [sample_program(rng, N, rng.choice([4, 8, 16])) for _ in range(n)]
        ros = rollouts(gen, tok, progs, mode, m, batch=gen_batch)
        out[f"acc_N{N}"] = sum(r["reward"] for r in ros) / n
        for kind in ("bad_state", "good_state_bad_resume", "other"):
            out[f"{kind}_N{N}"] = sum(r["failure"] == kind for r in ros) / n
        notes = [x["carried_tokens"] for r in ros for x in r["log"] if "carried_tokens" in x]
        out[f"carried_tok_N{N}"] = round(sum(notes) / len(notes), 1) if notes else 0.0
        out[f"empty_carry_N{N}"] = sum(c == 0 for c in notes) / len(notes) if notes else 0.0     # resets that carried nothing
        texts = [t for r in ros for t in r["texts"]]
        out[f"note_share_N{N}"] = sum("<mem>" in t for t in texts) / len(texts)                 # chunks that contain a note
        wipes = [x for r in ros for x in r["log"] if x.get("consumed") and x.get("advanced") and x.get("has_note")]
        for lab in ("alpha", "recent", "nextuse", "other"):                                      # which ordering rule the notes follow
            out[f"follows_{lab}_N{N}"] = round(sum(x["follows"] == lab for x in wipes) / len(wipes), 3) if wipes else 0.0
        nf = [x["needed_first"] for x in wipes if x["needed_first"] is not None]
        out[f"needed_first_N{N}"] = round(sum(nf) / len(nf), 3) if nf else 0.0                  # needed registers ahead of all others
    return out


def run_rl(args):
    # --resume_step K: continue an interrupted run from its saved checkpoint OUT/stepK. The program sequence is
    # replayed so steps K+1.. see the programs they would have seen; the optimizer's running averages start fresh.
    model, tok = load_policy(f"{args.out}/step{args.resume_step}" if args.resume_step else args.adapter)
    opt = torch.optim.AdamW(trainable(model), lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed + args.resume_step)    # the sampling inside generate
    # stage 1b: the shuffle has its own stream, so the programs and the sampled attempts are those of scope 'all'
    shuffle_rng = random.Random(7_000_003 * (args.seed + 1)) if args.reward_scope != "all" else None
    for _ in range(args.resume_step * args.programs):
        sample_program(rng, rng.randint(args.n_lo, args.n_hi), rng.choice([4, 8, 16]))
        if shuffle_rng:
            shuffle_rng.sample(range(args.group), args.group)
    if args.mem_frac and torch.cuda.is_available():
        # Several runs share one GPU. PyTorch keeps freed memory for reuse, and with batches of ever-changing size
        # one process can end up holding the whole card (seen 2026-12-14: 150 GB). Cap this process's share.
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    ref = None
    if args.kl > 0:                                    # a second, frozen copy of the warm-up policy to stay close to
        ref = load_policy(args.adapter)[0].eval()
        for q in ref.parameters():
            q.requires_grad_(False)
    dead = 0
    watch = {"start": None, "best": -1.0, "low": 0}
    write_manifest(args.out, args)
    now = {"step": 0}

    def save_rollouts(programs, groups):
        """One JSON line per sampled attempt: enough to recompute any note statistic or reward later."""
        with gzip.open(os.path.join(args.out, "rollouts.jsonl.gz"), "at", encoding="utf-8") as f:
            for gi, (p, g) in enumerate(zip(programs, groups)):
                for ai, ro in enumerate(g):
                    f.write(json.dumps({"step": now["step"], "group": gi, "attempt": ai, "N": ro["N"], "k": ro["k"],
                                        "program": render_program(p), "reward": ro["reward"], "pred": ro["pred"],
                                        "failure": ro["failure"], "texts": ro["texts"], "log": ro["log"]}) + "\n")

    def evaluate(step):
        """Held-out check, plus guardrails against a run that is winning reward by breaking the task (step 9, first
        attempt: both memory conditions stopped writing notes). Judged on 32-step programs, which cannot be
        finished without surviving resets. Nothing here rewards what a note says or how long it is."""
        ev = heldout_eval(model, tok, args.mode, args.m, args.eval_n, args.gen_batch)
        print(json.dumps({"step": step, "eval": ev}), flush=True)
        acc = ev["acc_N32"]
        if watch["start"] is None:
            watch["start"] = acc
        if step and acc > watch["best"]:               # keep the best checkpoint so far
            watch["best"] = acc
            model.save_pretrained(f"{args.out}/best")
            print(json.dumps({"step": step, "best_acc_N32": acc}), flush=True)
        watch["low"] = watch["low"] + 1 if acc < watch["start"] - 0.20 else 0
        why = None
        if watch["low"] >= 2:
            why = f"acc_N32 {acc:.2f} is more than 0.20 below its start {watch['start']:.2f} at two checks in a row"
        elif args.mode != "full" and ev["empty_carry_N32"] > 0.5:
            why = f"{ev['empty_carry_N32']:.0%} of resets on 32-step programs carried nothing"
        if why and not args.no_guard:
            model.save_pretrained(f"{args.out}/step{step}_aborted")
            print(json.dumps({"step": step, "aborted": why}), flush=True)
            raise SystemExit("guardrail: " + why)

    if args.eval_every and not args.resume_step:
        evaluate(0)                                    # the starting point, before any RL update
    for step in range(args.resume_step + 1, args.steps + 1):
        progs = [sample_program(rng, rng.randint(args.n_lo, args.n_hi), rng.choice([4, 8, 16])) for _ in range(args.programs)]
        now["step"] = step
        stats = grpo_step(model, tok, opt, progs, args.mode, args.m, G=args.group, shape=args.shape, gen_batch=args.gen_batch,
                          ref=ref, kl=args.kl, learn_batch=args.learn_batch, sink=save_rollouts if args.save_rollouts else None,
                          scope=args.reward_scope, shuffle_rng=shuffle_rng)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                   # hand cached memory back so the other runs can use it
        print(json.dumps({"step": step, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in stats.items()}}), flush=True)
        # Stop early only when EVERY rollout is wrong. Every rollout right (a control at its ceiling) also gives no
        # signal, but that run must keep going so its curve can be compared with the others.
        dead = dead + 1 if stats["groups_with_signal"] == 0 and stats["reward"] == 0 else 0
        if dead == 5:
            raise SystemExit("5 steps in a row with every rollout wrong. RL cannot learn from this "
                             "starting point: fix the warm-up or make the task easier (smaller N) before spending more GPU.")
        if step % 25 == 0 or step == args.steps:
            model.save_pretrained(f"{args.out}/step{step}")
        if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
            evaluate(step)


def run_bench(args):
    """Step 8: the same episodes generated one at a time and in batches. Reports tokens per second for each
    and whether the two ways produced the same episodes (greedy decoding, so they should)."""
    model, tok = load_policy(args.adapter)
    model.eval()
    gen = lambda prompts, C, s, stop: hf_generate(model, tok, prompts, C, s, stop)
    rng = random.Random(20_000 + args.seed)
    progs = [sample_program(rng, rng.choice([8, 16, 32]), rng.choice([4, 8, 16])) for _ in range(args.n)]
    rollouts(gen, tok, progs[:2], args.mode, args.m, batch=2)             # warm-up call, not timed
    runs = {}
    for b in dict.fromkeys([1, args.gen_batch]):
        if dev := device_of(model).type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        ros = rollouts(gen, tok, progs, args.mode, args.m, batch=b)
        dt = time.perf_counter() - t0
        n_tok = sum(len(g) for r in ros for _, g in r["chunks"])
        runs[b] = (ros, n_tok / dt)
        print(json.dumps({"gen_batch": b, "episodes": len(ros), "tokens": n_tok, "seconds": round(dt, 1),
                          "tokens_per_s": round(n_tok / dt), "accuracy": sum(r["reward"] for r in ros) / len(ros),
                          "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if dev else None}), flush=True)
    if len(runs) == 2:
        (a, sa), (b, sb) = runs.values()
        print(json.dumps({"speedup": round(sb / sa, 1),
                          "same_text": sum(x["texts"] == y["texts"] for x, y in zip(a, b)) / len(a),
                          "same_reward": sum(x["reward"] == y["reward"] for x, y in zip(a, b)) / len(a)}), flush=True)


# =============================================================================
# selftest: checks parts 1-4 with a character-level tokenizer and scripted "perfect" policies
# =============================================================================

class CharTok:
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def selftest():
    tok, rng = CharTok(), random.Random(0)
    for _ in range(200):
        p = sample_program(rng, rng.randint(4, 32), 4)
        states, gold = execute(p)
        answer = f"Answer: {states[-1][p.query]:02d}"
        full_text = "\n".join(gold) + "\n" + answer
        base_len = len(render_prompt(p))

        def full_policy(prompt_ids, C, sample, stop):          # continues the gold text from where it stopped
            rest = tok.encode(full_text[len(prompt_ids) - base_len:]) + [0]
            return rest[:C]

        def mem_policy(prompt_ids, C, sample, stop):           # resumes from pc in State, writes 4 lines + a dump
            prompt = tok.decode(prompt_ids)
            mt = re.search(r"\nState: pc=(\d+)", prompt)
            t = int(mt.group(1)) - 1 if mt else 0
            j = min(len(gold), t + 4)
            body = "\n".join(gold[t:j]) + "\n"
            if j == len(gold):
                return tok.encode(body + answer) + [0]
            return tok.encode(body + f"<mem>{dump(states[j], j + 1)}</mem>")

        def amnesiac_policy(prompt_ids, C, sample, stop):      # ignores State and restarts at line 1 every chunk
            return tok.encode("\n".join(gold[:4]) + "\n" + f"<mem>{dump(states[4], 5)}</mem>") if len(gold) > 4 \
                else tok.encode(full_text) + [0]

        def tail_policy(prompt_ids, C, sample, stop):          # finds the carried tail in the gold text and continues it
            state = re.search(r"\nState:(?: (.*))?\nTrace:\n$", tok.decode(prompt_ids), flags=re.S).group(1) or ""
            start = full_text.index(state) + len(state) if state else 0
            return (tok.encode(full_text[start:]) + [0])[:C]

        r = rollout(full_policy, tok, p, "full", C=192)
        assert r["reward"] == 1.0, r["texts"]
        for C in (192, 97, 61):                               # cuts land mid-line and inside "Answer: NN"
            r = rollout(tail_policy, tok, p, "tail", m=36, C=C, max_chunks=40)
            assert r["reward"] == 1.0 and r["failure"] == "correct", (C, r["texts"])
            assert all(x.get("resume_ok", 1.0) == 1.0 for x in r["log"]), (C, r["texts"], r["log"])
            o = rollout(tail_policy, tok, p, "tail", m=36, C=C, max_chunks=40, oracle=True)
            assert o["reward"] == 1.0, (C, o["texts"])
        r = rollout(mem_policy, tok, p, "learned", m=100, C=192)
        assert r["reward"] == 1.0 and all(x.get("fid_all", 1.0) == 1.0 and x.get("pc_ok", 1.0) == 1.0 for x in r["log"]), r["log"]
        r = rollout(mem_policy, tok, p, "learned", m=12, C=192)   # m too small for 4 registers: state is truncated
        assert all(x.get("fid_all", 0.0) < 1.0 for x in r["log"] if "fid_all" in x)
        if len(gold) > 4:
            r = rollout(amnesiac_policy, tok, p, "learned", m=100, C=192)
            assert r["reward"] == 0.0 and r["resets"] == 11 and r["log"][1]["progressed"] == 0.0
            assert r["failure"] == "good_state_bad_resume" and r["resume_score"] == 0.0, r["failure"]
            o = rollout(amnesiac_policy, tok, p, "learned", m=100, C=192, oracle=True)
            assert o["failure"] == "good_state_bad_resume"
            r = rollout(mem_policy, tok, p, "learned", m=100, C=192)
            assert r["resume_score"] == 1.0 and r["failure"] == "correct"
        many = rollouts(lambda qs, C, s, stop: [mem_policy(q, C, s, stop) for q in qs], tok, [p] * 5, "learned", batch=2)
        assert len(many) == 5 and all(x["reward"] == 1.0 and x["texts"] == many[0]["texts"] for x in many)
        for _ in range(3):                                     # the shared warm-up examples are well formed
            pi, ci = sft_example(rng, tok, p, "shared", 100)
            assert pi and ci and tok.decode(pi).startswith("Program:")
        for t in range(len(gold) + 1):                         # needed set is a subset of all registers; empty at the end unless query is dirty
            assert needed_after(p, t) <= set(p.init)
        assert needed_after(p, len(gold)) == {p.query}
    e = tok.encode                                             # batched rows are cut back to where they really ended
    assert trim_generation(tok, e("1: a.\n<mem>pc=2</mem>") + [0, 0, 0], ["</mem>"], {0}) == e("1: a.\n<mem>pc=2</mem>")
    assert trim_generation(tok, e("Answer: 05") + [0, 0, 0], ["</mem>"], {0}) == e("Answer: 05") + [0]
    assert trim_generation(tok, e("1: a.\n2: b"), ["</mem>"], {0}) == e("1: a.\n2: b")
    assert carry("tail", tok, tok.encode("abcdef"), 3) == "def"
    assert recover_registers("pc=5;a=01;b=9") == {"a": 1}
    assert recover_registers("3: b=b+7=28+7=35.\n4: c=a") == {"b": 35}
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "sft", "eval", "rl", "bench"])
    ap.add_argument("--mode", default="learned", choices=["full", "tail", "learned", "shared"])   # shared: sft only
    ap.add_argument("--m", type=int, default=100)
    ap.add_argument("--adapter")
    ap.add_argument("--out", default="ckpt/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)        # sft
    ap.add_argument("--n", type=int, default=50)           # eval: programs per N
    ap.add_argument("--lr", type=float, default=2e-5)      # rl
    ap.add_argument("--programs", type=int, default=8)     # rl: programs per step
    ap.add_argument("--group", type=int, default=8)        # rl: rollouts per program
    ap.add_argument("--n_lo", type=int, default=8)
    ap.add_argument("--n_hi", type=int, default=16)
    ap.add_argument("--oracle", action="store_true")       # eval: replace the carried text with the correct state
    ap.add_argument("--transcripts")                       # eval: append every episode to this .jsonl file
    ap.add_argument("--shape", type=float, default=0.0)    # rl: weight of the small resumption reward (0 = off)
    ap.add_argument("--resume_step", type=int, default=0)  # rl: continue from OUT/step<K> (a multiple of 25)
    ap.add_argument("--eval_every", type=int, default=0)   # rl: held-out greedy eval every this many steps (0 = off)
    ap.add_argument("--eval_n", type=int, default=30)      # rl: held-out programs per length
    ap.add_argument("--kl", type=float, default=0.0)       # rl: weight of the KL penalty to the starting policy (0 = off)
    ap.add_argument("--learn_batch", type=int, default=8)  # rl: chunks per forward/backward pass in the gradient step
    ap.add_argument("--mem_frac", type=float, default=0.0) # rl: cap on this process's share of GPU memory (0 = no cap)
    ap.add_argument("--no_guard", action="store_true")     # rl: do not abort when a guardrail trips
    ap.add_argument("--gen_bf16", action="store_true")     # generate in half precision on the GPU
    ap.add_argument("--gen_batch", type=int, default=64)   # eval, rl, bench: episodes generated per model call (1 = no batching)
    ap.add_argument("--note_mix", default="")              # sft --mode shared: e.g. alpha:1,recent:1,nextuse:1 (empty = alphabetical)
    ap.add_argument("--oracle_ideal", action="store_true") # eval: like --oracle, but the carried note lists the needed registers first
    ap.add_argument("--save_rollouts", action="store_true")  # rl: append every sampled attempt to OUT/rollouts.jsonl.gz
    ap.add_argument("--reward_scope", default="all", choices=["all", "note", "rest", "none"])  # rl, stage 1b: tokens that get the true advantage
    args = ap.parse_args()
    global GEN_BF16
    GEN_BF16 = args.gen_bf16
    {"selftest": lambda a: selftest(), "sft": run_sft, "eval": run_eval, "rl": run_rl, "bench": run_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
