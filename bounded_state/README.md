# Bounded-state reasoning with RL: results after the milestone

**Question.** Wipe a language model's context every 192 tokens and let it keep only a small note. Can it still finish a long calculation? Can reinforcement learning (RL) teach it to write a better note?

**Task.** A toy computer with `k` registers (`a`, `b`, ...) holding numbers 0-99. A program is `N` steps such as `c = c + a`. The model writes one trace line per step, then the final value of one register. Because the task is synthetic, the correct state at every step is known exactly.

**Memory rules** (what survives each wipe):

| Rule | Kept after a wipe |
|---|---|
| full | everything (no wipes); the ceiling |
| tail-m | the last `m` tokens the model wrote |
| learned-m | the first `m` tokens of a note the model writes itself (`<mem>...</mem>`) |

**Model.** Qwen2.5-0.5B-Instruct, frozen, with a trainable LoRA adapter (1.7% of parameters). Supervised warm-up (SFT) first, then RL with GRPO: 8 attempts per program, reward 1 for a correct final answer.

## Contents

| Path | What it is |
|---|---|
| `bounded_state_rl.py` | Task, memory rules, SFT, evaluation, RL (GRPO) |
| `step10_analysis.py` | Builds the tables and figures from the logs |
| `fig_rl_summary.py` | Figure 1 of the report, from `results/run_logs` |
| `results/tables/table_conditions.csv` | Accuracy and failure breakdown for every condition before RL |
| `results/tables/table_rl.csv` | Every RL run: held-out accuracy at start and end, update health |
| `results/figures/` | Figures 1-5 (listed below) |
| `results/run_logs/` | Evaluation and training logs, one file per run |

## Results

### 1. The first failure was resumption, not memory

A model warmed up only on full-context traces scores 100 / 100 / 98% on 8 / 16 / 32-step programs without wipes. With tail-100 memory it scores 100 / **0 / 0%**. Given the *correct* state at every wipe (oracle) it still scores 0%: after a wipe it restarts the program at line 1 and ignores the note. (`step4.log`, `step5a.log`, `step5b.log`)

### 2. A shared warm-up with resumption examples fixes it

One warm-up in which half the examples start mid-program from a carried state. All later runs start from this checkpoint. Accuracy, 50 programs per length (`step6.log`, `eval_*.log`, figures 1-2):

| Condition | 8 steps | 16 steps | 32 steps |
|---|---|---|---|
| full | 100% | 94% | 86% |
| tail-100 | 98% | 96% | 90% |
| learned-100 | 98% | 96% | 94% |
| tail-25 | 62% | 48% | 34% |
| learned-25 | 84% | 80% | 46% |

- With 100 tokens the whole state fits and wipes cost little.
- With 25 tokens accuracy falls as programs get longer, and most failures are now "state lost".
- A note the model writes itself beats a blind cut (learned-25 vs tail-25), before any RL.

### 3. RL at m = 25 learned to avoid the wipes instead of writing better notes

Six runs from the shared warm-up, two seeds each, trained on 8-16-step programs, tested on 30 unseen programs per length every 25 steps (`rl_*.log`, figures 3-5). Held-out accuracy at the start and the end:

| Run | 8 steps | 16 steps | 32 steps |
|---|---|---|---|
| full, seed 0 / 1 | 100 → 100% | 100 → 100% | 87 → 93% / 97% |
| tail-25, seed 0 / 1 | 70 → 100% | 43 → 53% | 43 → **20% / 3%** |
| learned-25, seed 0 / 1 | 70 → 100% | 63 → **0%** | 57 → **0%** |

The learned-25 runs ended at steps 130 and 104.

![Held-out accuracy during RL](results/figures/fig4_rl_heldout.png)

What happened:
- On 8-step programs accuracy rose to 100% while the tokens carried across wipes fell to 0: the model learned to finish short programs before the first wipe.
- learned-25 stopped writing notes. Its note shrank from about 22 tokens to 0, and every failure on longer programs became "state lost". On 16-step programs it reached 90% at step 75 (seed 0) before collapsing.
- tail-25 kept carrying 25 tokens, but what ended up in them helped less: accuracy on 32-step programs fell from 43% to 3-20%.
- The full-context control was unaffected.

**Why.** Training used programs of 8-16 steps, many of which fit in one 192-token chunk if no note is written. A run that skips the note avoids the wipe and earns full reward on those programs, so RL favoured it. Nothing in the objective held the policy near the warm-up model: the KL divergence was measured but not penalised.

**This is reward hacking:** RL improved the reward it was given, not the skill it was meant to teach.

### 4. Final round: the hacking is gone, but RL barely improves the note

Ten runs from the same shared warm-up, with three changes against the hacking above:

1. Train only on programs long enough that every episode hits wipes: `--n_lo 24 --n_hi 32`.
2. A KL penalty towards the warm-up policy: `--kl 0.02`.
3. Guardrails: a run stops if 32-step accuracy or note length falls well below its starting value, and the best checkpoint is kept in `<out>/best`. No run triggered them.

Six runs use the plain reward. Four more add a small reward for resuming correctly after each wipe (`--shape 0.1`), for the two memory-limited conditions. Two seeds each, 200 steps, tested on 50 unseen programs per length every 25 steps (`rl2_*.log`, figures 3-5 with suffix `_rl2` and `_rl2_shaped`). Held-out accuracy at the start and the end:

| Run | 8 steps | 16 steps | 32 steps |
|---|---|---|---|
| full, seed 0 / 1 | 100 → 100% | 98 → 100% | 86 → **100% / 100%** |
| tail-25, seed 0 / 1 | 62 → 80% / 82% | 42 → 66% / 66% | 46 → 48% / 44% |
| learned-25, seed 0 / 1 | 76 → 78% / 80% | 58 → 64% / 64% | 56 → 62% / 56% |
| tail-25 + resumption reward | 62 → 80% / 78% | 42 → 50% / 42% | 46 → 42% / 46% |
| learned-25 + resumption reward | 76 → 80% / 78% | 58 → 58% / 64% | 56 → 56% / 64% |

![Held-out accuracy during RL, final round](results/figures/fig4_rl_heldout_rl2.png)

What happened:
- **No reward hacking.** learned-25 kept writing notes of about 21-23 tokens throughout (they fell to 0 in section 3), and no run collapsed.
- **Little learning where memory is tight.** On 32-step programs every memory-limited run ends within 6 points of where it started, about the noise level for 50 programs. Only the full-context control, which has no wipes, clearly improved.
- **The resumption reward gave more signal, not better notes.** The share of training groups with any reward difference rose from about 0.2 to 0.77 for learned-25, but accuracy did not move.
- **The bottleneck is writing the note.** After RL, most failures are still "state lost" (wrong values in the note before the wipe); "state fine, resumed wrong" stays small, and is zero for tail-25 (`after_rl2_*.log`, `fig5_outcomes_rl_rl2.png`).
- **The main finding holds.** A note the model writes itself still beats keeping the last 25 tokens on long programs: about 56-64% against 42-48%.

**Conclusion.** Training on long programs with a KL penalty and guardrails stops RL from gaming the wipes. With a 0.5B model and 200 steps it keeps the note-writing skill stable but does not improve it; a larger model or a longer budget would be needed to test whether RL can.

## Final runs (round 2, state-budget sweep, 64-step programs, correct-state and corruption tests)

One command on a GPU box (1x A100 80GB; inside `bounded_state/`, with the shared warm-up in `ckpt/shared`):

```bash
bash run_final.sh      # ~10 min of checks in the foreground, then everything runs in the background
bash status.sh         # RL queue, ETA, latest held-out accuracy, finished evaluations
```

| What | Detail |
|---|---|
| RL round 2 (priority order, 2 runs at a time per GPU) | m = 25, programs of 24-32 steps, 100 steps, guardrails on, each without and with the resumption reward (`_shape`, 0.1): learned seed 0, tail seed 0, learned seed 1, then full seed 0. With 2+ GPUs also tail seed 1 and full seed 1. No run is started after `LAST_START` (default Wed 2026-12-16 11:00 New York time). |
| Evals before RL (100 programs per length) | learned-25: own note / correct state cut to 25 tokens / needed registers only / complete state. learned-100: own note / one needed register corrupted / one unneeded register corrupted. State budget: tail and learned at m = 25, 50, 100, tail-200, full. 64-step programs (20 chunks): full, learned-100, learned-25, tail-100. |
| Evals after RL (as each run finishes) | best and last checkpoint with its own memory; best with a complete correct state |
| Analysis (redone after every run) | `gpu_results/analysis/`: `table_conditions.csv` (95% bootstrap intervals), `table_by_k.csv`, `table_rl.csv`, figures 1-7 |

Settings: `STEPS=75`, `RL_SLOTS=1` (if memory is tight), `LAST_START=2026-12-16T09:00-05:00`, `SKIP_SMOKE=1`.
Restart-safe: running it again continues every RL run from its last 25-step checkpoint and skips finished evaluations.

Oracles: `--oracle full` hands over the complete correct state (not cut to m), so it is the clean "given a correct
state, can it resume?" test. `--oracle needed` hands over pc and only the registers still needed later, cut to m.
The old `--oracle` (now `--oracle budget`) cuts the correct state by the same rule and budget as the mode, which at
m = 25 is not a complete state for k = 8 or 16.

Corruption: `--corrupt needed` changes one still-needed register in the carried note at the first reset, to a value
that provably changes the answer (a model that uses its note perfectly scores 0%). `--corrupt unneeded` changes a
register that can no longer affect the answer (accuracy should not drop).

Not run, and why: learned-200 (a complete note is at most ~78 tokens, so it equals learned-100); RL at m = 50/100/200
(about 6 GPU-hours per run; m = 100 is already at 90-98% before RL); the hidden-state probe (a probe on the final
answer needs the remaining steps executed, not only the state, so it would not measure what the state keeps).

## Figures

| File | Shows |
|---|---|
| `fig1_conditions.png` | Accuracy vs program length for each condition after the shared warm-up |
| `fig2_outcomes_before_rl.png` | Why episodes failed, per condition, before RL |
| `fig3_rl_training_reward.png` | Training reward during RL |
| `fig4_rl_heldout.png` | Held-out accuracy during RL, per program length |
| `fig5_outcomes_rl.png` | Failure breakdown before and after RL |
| `fig3/4/5_..._rl2.png` | The same three plots for the final round, plain reward |
| `fig3/4/5_..._rl2_shaped.png` | The same three plots for the final round, with the resumption reward |

## Reproducing

```bash
pip install torch transformers peft matplotlib
python bounded_state_rl.py selftest                                   # CPU check
python bounded_state_rl.py sft  --mode shared --out ckpt/shared --steps 600
python bounded_state_rl.py eval --mode learned --m 25 --adapter ckpt/shared --n 50
python bounded_state_rl.py rl   --mode learned --m 25 --adapter ckpt/shared --out ckpt/rl_learned_s0 --seed 0 --steps 200 --eval_every 25 --no_guard
python bounded_state_rl.py rl   --mode learned --m 25 --adapter ckpt/shared --out ckpt/rl2_learned_s0 --seed 0 --steps 200 --eval_every 25 --eval_n 50 --n_lo 24 --n_hi 32 --kl 0.02
```

The first RL command reproduces a section 3 run; `--no_guard` keeps it running past the collapse, as those runs did. The second reproduces a final-round run; add `--shape 0.1` for the resumption reward.

Logs in `results/run_logs` have model-loading and download messages removed; everything else is as produced.
