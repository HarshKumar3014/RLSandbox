# Final runs (Harsh, 2026-12-15/16): evaluations and RL without the KL penalty

Produced by `bounded_state/run_final.sh` on one A100 80GB (vast.ai), ~14 h. Every number below is in
`run_logs/` (one log per run or evaluation) and can be recomputed from the transcripts in `eval/`.

**Not the same runs as `../run_logs/rl2_*.log`** (renamed here to `nokl_*` so the names do not clash). Those are Mia's round 2 (KL penalty 0.02, 200 steps, her
warm-up). These use a **separately trained shared warm-up** (same recipe: `sft --mode shared --steps 600`,
check accuracy 1.00 on learned-100 / 16-step programs), **no KL penalty**, 100 RL steps, the same long training
programs (24-32 steps), guardrails and resumption reward (0.1). Checkpoints are not included.

## Folders
- `run_logs/`: RL training logs (`nokl_*.log`), evaluations before RL from the retrained warm-up (`retrained_*.log`) and after RL (`after_nokl_*.log`), warm-up (`sft_shared.log`, `warmup_check.log`), smoke tests and `pipeline.log`.
- `eval/`: one transcript per evaluation (`.jsonl.gz`): program, gold answer, every chunk's text, prediction, failure class, per-reset log.
- `analysis/`: `table_conditions.csv` (accuracy with 95% bootstrap intervals), `table_by_k.csv`, `table_rl.csv` (also lists round 1, `rl_*`), figures from `step10_analysis.py`.

For the same evaluations from the **released** shared warm-up (the checkpoint of the report), see `../release_evals/`.

All evaluations: 100 programs per length, greedy decoding. Accuracy in % for programs of 8 / 16 / 32 steps.

## Before RL
| Condition | 8 / 16 / 32 |
|---|---|
| full context | 100 / 97 / 97 |
| learned note, m = 25 | 87 / 57 / 44 |
| learned note, m = 50 | 91 / 81 / 71 |
| learned note, m = 100 | 100 / 97 / 94 |
| tail, m = 25 | 78 / 31 / 30 |
| tail, m = 50 | 92 / 64 / 61 |
| tail, m = 100 | 100 / 97 / 94 |
| tail, m = 200 | 100 / 97 / 96 |

**Correct state handed over at every reset (learned note, m = 25)**
| Carried text | 8 / 16 / 32 |
|---|---|
| model's own note | 87 / 57 / 44 |
| true full dump, cut to 25 tokens (`--oracle budget`) | 87 / 63 / 60 |
| position + needed registers only, cut to 25 tokens (`--oracle needed`) | 99 / 99 / 100 |
| complete true state, not cut (`--oracle full`) | 100 / 99 / 100 |

**Corruption test (learned note, m = 100).** At the first reset one register in the carried note is changed.
| | 8 / 16 / 32 |
|---|---|
| no change | 100 / 97 / 94 |
| a register that can no longer affect the answer | 100 / 97 / 94 |
| a register still needed, to a value that provably changes the answer | 38 / 19 / 9 |

Accuracy over all episodes; short programs that finish before the first reset are never corrupted.

**64-step programs** (twice the longest training program, 20 chunks)
| Condition | Accuracy |
|---|---|
| full context | 22 |
| tail, m = 100 | 72 |
| learned note, m = 100 | 58 |
| learned note, m = 25 | 16 |

Full context never runs out of room (0 of 100 hit the chunk limit). It writes `Answer:` early: 36 of its 78 failures
stop at step 34, most of the rest by step 44.

## RL without the KL penalty (m = 25)
| Run | stopped | best checkpoint (step) | last checkpoint | best, complete state given |
|---|---|---|---|---|
| learned, seed 0 | guardrail at 75 | 87 / 54 / 46 (25) | 88 / 76 / 3 | 100 / 98 / 100 |
| learned, seed 0, resumption reward | guardrail at 100 | 88 / 53 / 43 (50) | 88 / 76 / 0 | 100 / 99 / 100 |
| learned, seed 1 | guardrail at 75 | 88 / 55 / 45 (25) | 87 / 73 / 0 | 100 / 98 / 100 |
| learned, seed 1, resumption reward | 100 steps | 88 / 56 / 44 (75) | 88 / 75 / 0 | 100 / 98 / 99 |
| tail, seed 0 | 100 steps | 81 / 31 / 34 (75) | 81 / 31 / 38 | 100 / 98 / 99 |
| tail, seed 0, resumption reward | 100 steps | 78 / 32 / 35 (75) | 83 / 31 / 37 | 100 / 99 / 100 |
| full context, seed 0 | 100 steps | 100 / 97 / 100 (100) | same | n/a |

All four learned-note runs collapse the same way: the note shrinks from 22 to about 14 tokens, 16-step accuracy
rises by about 20 points and 32-step accuracy falls to 0-3%. The resumption reward delays it (best checkpoint at
step 50 and 75 instead of 25) but does not prevent it. With the KL penalty (Mia's round 2) no run collapsed. The two rounds also differ in warm-up
checkpoint and run length (200 steps), but every learned run here collapsed by step 75-100, so the KL penalty is
the likely reason the notes stay intact on long training programs.
