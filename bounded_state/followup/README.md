# Follow-up: does RL pick the better note when it has a choice?

This is the first of the two follow-up experiments behind the Analysis paragraphs "Why RL did not find the better
note" and "A controlled follow-up" of the report (`report/main.pdf`). Both were run after the main experiments. The
second one, with a shuffled-reward control, is described [below](#controlled-follow-up-which-tokens-does-the-reward-act-on).

**Question.** In the main experiments RL never changed what the model writes in its note. Our explanation was that
all 8 attempts on a program wrote the same note, so the reward had nothing to choose between. Here the warm-up is
taught two note orders, and every sampled attempt is saved as text, so the explanation can be checked directly.

**Setup.** Notes are cut to 25 tokens, so only the first four or five registers survive. Two warm-ups, two seeds each:

| Warm-up | Notes list the registers |
|---|---|
| alphabetical (`w_alpha_0`, `w_alpha_1`) | a, b, c, ... |
| mixed (`w_mix_0`, `w_mix_1`) | either alphabetically or most recently written first, chosen at random per note |

Each warm-up is followed by one RL run with answer reward only (`A_w0`, `A_w1` from the alphabetical warm-ups,
`C_w0`, `C_w1` from the mixed ones): 200 steps, programs of 16 to 32 steps, KL penalty 0.02. Every adapter is tested
before and after on the same 600 programs (200 each of 8, 16 and 32 steps), greedy.

## Result

| | Alphabetical runs | Mixed runs |
|---|---|---|
| Different note orders among the 8 attempts on a program | 1.0 | 3.7 to 3.8 |
| Recent-first notes, first to last 25 steps of RL | none | 48% to 69%, 33% to 53% |
| Accuracy, 16 steps, 8 or 16 registers, before to after | 46% to 69%, 49% to 68% | 60% to 69%, 55% to 71% |
| Accuracy, 32 steps, all programs, before to after | 37.5% to 5.0%, 42.5% to 0.0% | 38.5% to 44.5%, 38.5% to 43.0% |

- With one note order there is nothing for RL to select; with two, the notes move towards recent-first.
- That move explains about one point of the accuracy gain. Most of it comes from writing more lines per chunk, which
  happens in all four runs.
- No note order outside the warm-up appears.
- Both alphabetical runs were stopped by the accuracy guardrail (`A_w1` at step 75, `A_w0` at step 175). Under
  greedy decoding they stop writing notes partway through a 32-step program, run out of room and start again from
  line 1. Sampled attempts on programs of 28 to 32 steps stayed near 40% correct.
- The mixed warm-up lists every register exactly once in only 85% and 71% of its notes, so treat this as preliminary.
- A warm-up trained to list the needed registers first (`w_ideal_0`) did not learn to: 15% on 32-step programs with
  8 or 16 registers after 600 steps and 27% after 1,200 (5 and 9 of 33 programs), against 100% for a model that is
  handed such notes (`results/eval/w_ideal_0_m25_600steps`, `w_ideal_0_m25`, `w_mix_0_ideal_note`).

## Controlled follow-up: which tokens does the reward act on?

The runs above have no control for drift. Here one switch (`--reward_scope`) decides which tokens of an attempt are
trained with the attempt's own advantage; the other tokens get the advantage of a random attempt of the same group.

| Arm | True reward on | Runs |
|---|---|---|
| C | every token | `C_w0`, `C_w1` (the runs above), `C_w2` |
| S | no token: the shuffled-reward control | `S_w0`, `S_w1`, `S_w2` |
| N | the note tokens only | `N_w0`, `N_w1` |
| R | every token except the note | `R_w0`, `R_w1` |
| AN | the note tokens only, from the alphabetical warm-ups | `AN_w0`, `AN_w1` |
| AS | every token plus the resumption reward, alphabetical warm-up, 100 steps | `AS_w1` |

Runs with the same ending (`_w0`, `_w1`, `_w2`) share starting weights, seed and training programs. Every compared
adapter was tested on 400 programs per length (8 seeds of 50), greedy.

Each arm minus the shuffled control of its set, on programs with 8 or 16 registers (Table 4 of the report):

| True reward on | Recent-first notes, points | Lines per chunk | 16-step accuracy, points | 8-step accuracy, points |
|---|---|---|---|---|
| all tokens | +18, +17, +15 | +0.9, +1.0, +1.0 | +8.8, +14.2, +1.9 | +1.1, +4.6, +1.8 |
| note tokens only | +17, +20 | -0.3, +0.1 | +2.3, +8.0 | +5.3, +8.5 |
| other tokens only | -13, -17 | +0.4, +1.1 | +1.5, +13.8 | -4.6, -7.8 |

Note order and lines per chunk are measured on the sampled attempts of the last 50 RL steps; accuracy is greedy at
step 200. The 8-step column was added after the runs.

- The reward does move the notes, and reward on the note tokens alone is enough.
- The controls alone moved -7, +8 and +13 points in note order and -5.4, -1.1 and +11.5 points in 16-step accuracy,
  so a single before-and-after comparison (as in the first table above) is weak evidence here.
- With reward on the note tokens only, neither alphabetical run met the guardrail's condition in 200 steps (32-step
  accuracy 36.0% and 43.2% at step 200; the all-token runs above had fallen to 4.5% and 0.0% on the same 400
  programs). They also gained nothing on 16-step programs.
- The intervals in the read-outs resample programs inside a pair of runs. They do not include run-to-run variation.

## Files

| File | What it is |
|---|---|
| `bounded_state_rl.py` | `../bounded_state_rl.py` with the additions these experiments needed, all off by default: `--note_mix` (warm-up notes in a mix of orders), `--save_rollouts` (keep every sampled attempt), a record of the note at every reset, and `--reward_scope all|note|rest|none` |
| `note_strategies.py` | the note orders, and the reader that says which order a note follows |
| `stage1_gates.py` | read-out from saved attempts: note validity, order shares, variety inside a group |
| `stage1_analysis.py` | all numbers above, recomputed from the raw files with its own interpreter and note reader (it does not import the training code) |
| `results/analysis_readout.txt` | the output of `stage1_analysis.py` |
| `stage1b_analysis.py` | the numbers of the controlled follow-up: arm minus control on the same programs, with intervals (reuses `stage1_analysis.py`) |
| `stage1b_check.py` | a second, separate recomputation of the same numbers (answers re-checked by re-running each program, its own note reader and bootstrap) |
| `results/stage1b_readout.txt`, `results/stage1b_check_readout.txt` | the outputs of those two scripts. The run files of the controlled follow-up (sampled attempts, logs and transcripts, about 50 MB compressed) are not in the repository |
| `results/runs/*/rollouts.jsonl.gz` | every sampled attempt of the four RL runs and of the three 6-step check runs (`g_*`) |
| `results/eval/*.jsonl.gz` | greedy transcripts: `*_before` and `*_step*` are the 600-program tests; the four others are the 150-program checks of the warm-ups |
| `results/extra_checks/` | the two alphabetical runs tested at their last checkpoint before the accuracy drop |
| `results/run_logs/` | training and evaluation logs, and the read-outs printed during the runs |

## Reproduce

The analysis needs no model and no GPU (about 10 seconds):

```bash
python stage1_analysis.py results
```

The runs themselves (needs torch, transformers, peft):

```bash
python bounded_state_rl.py sft  --mode shared --seed 0 --steps 600 --out ckpt/w_alpha_0
python bounded_state_rl.py sft  --mode shared --seed 0 --steps 600 --note_mix alpha:1,recent:1 --out ckpt/w_mix_0
python bounded_state_rl.py rl   --mode learned --m 25 --adapter ckpt/w_mix_0 --out runs/C_w0 --seed 0 --steps 200 \
    --n_lo 16 --n_hi 32 --kl 0.02 --eval_every 25 --eval_n 50 --save_rollouts
python bounded_state_rl.py eval --mode learned --m 25 --adapter runs/C_w0/step200 --n 50 --seed 0 \
    --transcripts eval/C_w0_step200.jsonl        # repeat with --seed 1, 2, 3 (appends to the same file)
```

The controlled follow-up uses the same `rl` command plus `--reward_scope note`, `rest` or `none`, with
`--learn_batch 2 --no_guard`, one run per scope from each warm-up and the same `--seed` as the run it is compared with.
Its tests use `--seed 0` to `7`. With its run files in `RESULTS_DIR/runs`, `logs` and `eval8`:

```bash
python stage1b_analysis.py RESULTS_DIR --stop 200
python stage1b_check.py RESULTS_DIR/runs RESULTS_DIR/logs RESULTS_DIR/eval8 --stop 200
```

Checkpoints are not included.
