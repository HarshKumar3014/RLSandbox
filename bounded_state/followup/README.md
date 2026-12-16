# Follow-up: does RL pick the better note when it has a choice?

This is the experiment behind the paragraph "A follow-up test of this explanation" in the Analysis section of the
report (`report/main.pdf`). It was run after the main experiments.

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

## Files

| File | What it is |
|---|---|
| `bounded_state_rl.py` | `../bounded_state_rl.py` with the additions this experiment needed, all off by default: `--note_mix` (warm-up notes in a mix of orders), `--save_rollouts` (keep every sampled attempt), a record of the note at every reset |
| `note_strategies.py` | the note orders, and the reader that says which order a note follows |
| `stage1_gates.py` | read-out from saved attempts: note validity, order shares, variety inside a group |
| `stage1_analysis.py` | all numbers above, recomputed from the raw files with its own interpreter and note reader (it does not import the training code) |
| `results/analysis_readout.txt` | the output of `stage1_analysis.py` |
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

Checkpoints are not included.
