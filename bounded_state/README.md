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

### Next round

The code in this folder already supports the changes; the runs above used none of them.

1. Train only on programs long enough that every episode hits wipes: `--n_lo 24 --n_hi 32`.
2. Add a KL penalty towards the warm-up policy: `--kl` (0 = off, the setting used above).
3. Guardrails, on by default: a run stops if 32-step accuracy or note length falls well below its starting value, and the best checkpoint is kept in `<out>/best`. `--no_guard` turns them off, which matches the runs above.

## Final runs (round 2 + correct-state and corruption tests)

One command on a GPU box (1x A100 80GB is enough; inside `bounded_state/`, with the shared warm-up in `ckpt/shared`):

```bash
bash run_final.sh      # ~10 min of checks in the foreground, then everything runs in the background
bash status.sh         # progress, ETA, latest held-out accuracy, finished evaluations
```

| What | Detail |
|---|---|
| RL round 2 | learned-25, programs of 24-32 steps, 100 steps, seed 0, without and with the resumption reward (`--shape 0.1`). Guardrails on. |
| Evals before RL (100 programs per length) | learned-25: own note / correct state cut to 25 tokens / needed registers only / complete state. learned-100: own note / one needed register corrupted / one unneeded register corrupted. tail-25, full. |
| Evals after RL | best and last checkpoint of each run: own note and complete-state oracle |
| Analysis | `gpu_results/analysis/`: `table_conditions.csv` (with 95% bootstrap intervals), `table_by_k.csv`, figures 1-6 |

`EXTRA=1 bash run_final.sh` also queues seed-1 runs afterwards. `STEPS=75 bash run_final.sh` shortens the RL runs.

Oracles: `--oracle full` hands over the complete correct state (not cut to m), so it is the clean "given a correct
state, can it resume?" test. `--oracle needed` hands over pc and only the registers still needed later, cut to m.
The old `--oracle` (now `--oracle budget`) cuts the correct state by the same rule and budget as the mode, which at
m = 25 is not a complete state for k = 8 or 16.

Corruption: `--corrupt needed` changes one still-needed register in the carried note at the first reset, to a value
that provably changes the answer (a model that uses its note perfectly scores 0%). `--corrupt unneeded` changes a
register that can no longer affect the answer (accuracy should not drop).

## Figures

| File | Shows |
|---|---|
| `fig1_conditions.png` | Accuracy vs program length for each condition after the shared warm-up |
| `fig2_outcomes_before_rl.png` | Why episodes failed, per condition, before RL |
| `fig3_rl_training_reward.png` | Training reward during RL |
| `fig4_rl_heldout.png` | Held-out accuracy during RL, per program length |
| `fig5_outcomes_rl.png` | Failure breakdown before and after RL |

## Reproducing

```bash
pip install torch transformers peft matplotlib
python bounded_state_rl.py selftest                                   # CPU check
python bounded_state_rl.py sft  --mode shared --out ckpt/shared --steps 600
python bounded_state_rl.py eval --mode learned --m 25 --adapter ckpt/shared --n 50
python bounded_state_rl.py rl   --mode learned --m 25 --adapter ckpt/shared --out ckpt/rl_learned_s0 --seed 0 --steps 200 --eval_every 25 --no_guard
```

The RL command reproduces a step 9 run; `--no_guard` keeps it running past the collapse, as those runs did.

Logs in `results/run_logs` have model-loading and download messages removed; everything else is as produced.
