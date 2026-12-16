# Evaluations from the released shared warm-up (2026-12-16)

Evaluations only, no RL. Adapter: `warmup_shared.tar.gz` from release `bounded-state-rl-v1` (sha256 starts
`01fff51ad382ce92`), the checkpoint every RL run in the report starts from. Evaluation set of the report:
`--n 50`, seed 0, 50 programs per length, greedy decoding. Produced by `bounded_state/run_release_evals.sh`
on one A100 80GB in 26 minutes.

- `run_logs/<name>.log`: one log per evaluation; `pipeline.log` lists them all.
- `eval/<name>.jsonl.gz`: transcripts (program, gold answer, every chunk, prediction, failure class, per-reset log).

Accuracy in % for programs of 8 / 16 / 32 steps.

## Reproduces the report's Table 1 exactly
| Condition | here | report |
|---|---|---|
| full context | 100 / 94 / 86 | 100 / 94 / 86 |
| tail, 100 tokens | 98 / 96 / 90 | 98 / 96 / 90 |
| learned note, 100 tokens | 98 / 96 / 94 | 98 / 96 / 94 |
| tail, 25 tokens | 62 / 48 / 34 | 62 / 48 / 34 |
| learned note, 25 tokens | 84 / 80 / 46 | 84 / 80 / 46 |
| learned note, 25 tokens, true dump cut to 25 tokens (`--oracle budget`) | 84 / 84 / 58 | 84 / 84 / 58 |

## Correct state handed over at every reset (learned note, m = 25)
| Carried text | 8 / 16 / 32 |
|---|---|
| model's own note | 84 / 80 / 46 |
| true full dump, cut to 25 tokens (`--oracle budget`) | 84 / 84 / 58 |
| position + needed registers only, cut to 25 tokens (`--oracle needed`) | 100 / 98 / 98 |
| complete true state, not cut (`--oracle full`) | 98 / 98 / 98 |

A note with only the needed registers fits in 25 tokens and gives full-context accuracy or better (86% on 32-step
programs). The gap at 25 tokens is the note's content, not the budget or the ability to resume.

## Corruption test (learned note, m = 100)
At the first reset one register in the carried note is changed.

| Changed register | all episodes, 8 / 16 / 32 | episodes actually corrupted | accuracy on those |
|---|---|---|---|
| none | 98 / 96 / 94 | - | - |
| can no longer affect the answer | 98 / 96 / 94 | 50 / 50 / 50 | 98 / 96 / 94 |
| still needed, to a value that provably changes the answer | 36 / 10 / 4 | 31 / 44 / 47 | 0 / 0 / 0 |

Episodes that finish before the first reset are not corrupted. Every corrupted episode answers wrong, every
episode with a dead register changed is unaffected: the model reads the values from its note.

## State budget m
| m | tail | learned note |
|---|---|---|
| 25 | 62 / 48 / 34 | 84 / 80 / 46 |
| 50 | 88 / 64 / 72 | 92 / 86 / 82 |
| 100 | 98 / 96 / 90 | 98 / 96 / 94 |
| 200 | 98 / 94 / 90 | = 100 (a full note is at most ~78 tokens) |
| full context | 100 / 94 / 86 | |

## 64-step programs (twice the longest training program; 20 chunks, 50 programs)
| Condition | Accuracy | Failures |
|---|---|---|
| full context | 34 | 33 "other"; 26 of them write all ~64 lines and get a value wrong |
| tail, 100 tokens | 74 | 7 state lost, 6 state fine but resumed wrong |
| learned note, 100 tokens | 50 | 4 state lost, 21 state fine but resumed wrong |
| learned note, 25 tokens | 8 | 26 state lost, 20 resumed wrong |

Both bounded rules at 100 tokens beat full context on programs twice the training length. Full context does not run
out of room (2 of 50 hit the chunk limit). With the retrained warm-up in `../final_runs/` full context failed by
stopping early (around step 34); with this warm-up it mostly finishes the trace and gets values wrong.
