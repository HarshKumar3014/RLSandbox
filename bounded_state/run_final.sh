#!/usr/bin/env bash
# Final runs, one command. On the GPU box, inside bounded_state/:
#
#   bash run_final.sh              # checks (~10 min, watch them), then everything else runs in the background
#   bash status.sh                 # progress, ETA, latest held-out accuracy, finished evaluations (any time)
#
# Everything starts from the shared warm-up checkpoint ckpt/shared. Two kinds of workers run at the same time:
#
#   RL slots (RL_SLOTS per GPU, default 2) take RL runs from this queue, most important first. Round 2: m = 25,
#   programs of 24-32 steps, 100 steps, guardrails on. "_shape" = with the small resumption reward (0.1).
#       1-2  learned  seed 0  without / with shaping
#       3-4  tail     seed 0  without / with shaping        (tail vs learned after RL)
#       5-6  learned  seed 1  without / with shaping        (second seed)
#       7    full     seed 0                                (budget-matched control on the same programs)
#       8-10 tail seed 1 x2, full seed 1                    (only with 2+ GPUs)
#   No RL run is STARTED after LAST_START (default Wed 2026-12-16 11:00 New York time), so everything is finished, evaluated
#   and analysed by Wednesday evening. Runs that did not start are reported as skipped.
#
#   One eval worker (on the last GPU), 100 programs per length:
#     before RL   learned-25: own note / complete correct state / needed registers only / correct state cut to 25
#                 learned-100: own note / one needed register corrupted / one unneeded register corrupted
#                 state-budget sweep: tail and learned at m = 25, 50, 100, tail-200 (learned-200 = learned-100: a
#                 complete note is at most ~78 tokens), full context
#                 64-step programs (twice the training length; 20 chunks instead of 12): full, learned-100,
#                 learned-25, tail-100
#     after RL    as each RL run finishes: its best and last checkpoint with its own memory, and the best one with
#                 a complete correct state. The analysis is redone after each, so gpu_results/analysis is always
#                 up to date.
#
# Settings (environment variables):  STEPS=75  RL_SLOTS=1  LAST_START=2026-12-16T09:00-05:00  NEVAL=100  SKIP_SMOKE=1
# Restart-safe: running the script again continues every RL run from its last 25-step checkpoint and skips finished
# evaluations. A crashed run is resumed automatically (twice at most). A run stopped by a guardrail is a result,
# not a crash: it is not restarted.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
STEPS=${STEPS:-100}
NEVAL=${NEVAL:-100}
RL_SLOTS=${RL_SLOTS:-2}
LAST_START=${LAST_START:-2026-12-16T11:00-05:00}
STAGGER=${STAGGER:-60}   # seconds between RL slot start-ups
POLL=${POLL:-120}         # seconds between checks for finished RL runs
SKIP_SMOKE=${SKIP_SMOKE:-0}
ADAPTER=${ADAPTER:-ckpt/shared}
LOG=gpu_results/logs
OUT=gpu_results/analysis
mkdir -p "$LOG" "$OUT" ckpt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
ts() { date "+%a %H:%M"; }
to_epoch() { "$PY" -c "import datetime, sys; print(int(datetime.datetime.fromisoformat(sys.argv[1]).timestamp()))" "$1" 2>/dev/null; }

JOBS=(  # name:mode:seed:shape, in priority order
  rl2_learned_s0:learned:0:0
  rl2_learned_s0_shape:learned:0:0.1
  rl2_tail_s0:tail:0:0
  rl2_tail_s0_shape:tail:0:0.1
  rl2_learned_s1:learned:1:0
  rl2_learned_s1_shape:learned:1:0.1
  rl2_full_s0:full:0:0
)
MORE_JOBS=(rl2_tail_s1:tail:1:0 rl2_tail_s1_shape:tail:1:0.1 rl2_full_s1:full:1:0)

BEFORE=(  # name | eval arguments, in priority order
  "eval2_learned_25|--mode learned --m 25"
  "eval2_learned_25_oracle_full|--mode learned --m 25 --oracle full"
  "eval2_learned_25_oracle_needed|--mode learned --m 25 --oracle needed"
  "eval2_learned_25_oracle_budget|--mode learned --m 25 --oracle budget"
  "eval2_learned_100|--mode learned --m 100"
  "eval2_learned_100_corrupt_needed|--mode learned --m 100 --corrupt needed"
  "eval2_learned_100_corrupt_unneeded|--mode learned --m 100 --corrupt unneeded"
  "eval2_tail_25|--mode tail --m 25"
  "eval2_full|--mode full"
  "eval2_tail_100|--mode tail --m 100"
  "eval2_tail_50|--mode tail --m 50"
  "eval2_learned_50|--mode learned --m 50"
  "eval2_tail_200|--mode tail --m 200"
  "eval2_N64_full|--mode full --Ns 64 --max_chunks 20"
  "eval2_N64_learned_100|--mode learned --m 100 --Ns 64 --max_chunks 20"
  "eval2_N64_learned_25|--mode learned --m 25 --Ns 64 --max_chunks 20"
  "eval2_N64_tail_100|--mode tail --m 100 --Ns 64 --max_chunks 20"
)

# ------------------------------------------------------------------------------------------------------------------
last_ckpt() {  # name : highest saved step (0 if none)
  local s
  s=$(ls -d ckpt/"$1"/step[0-9]* 2>/dev/null | grep -E 'step[0-9]+$' | sed 's/.*step//' | sort -n | tail -1)
  echo "${s:-0}"
}

trim_log() {  # log step : drop log lines of steps after the checkpoint we resume from, so no step is counted twice
  "$PY" - "$1" "$2" <<'EOF'
import json, sys
path, k = sys.argv[1], int(sys.argv[2])
keep = []
for line in open(path, encoding="utf-8"):
    if line.startswith("{"):
        try:
            step = json.loads(line).get("step")
        except ValueError:
            continue
        if step is not None and step > k:
            continue
    keep.append(line)
open(path, "w", encoding="utf-8").writelines(keep)
EOF
}

rl_run() {  # name mode seed shape : one RL run; continues from its last checkpoint after a crash or a restart
  local name=$1 mode=$2 seed=$3 shape=$4 log=$LOG/$1.log tries=0 resume
  [ -f "$LOG/$name.start" ] || date +%s > "$LOG/$name.start"
  resume=$(last_ckpt "$name")
  [ -f "$log" ] && trim_log "$log" "$resume"
  echo "$(ts) RL $name started on GPU ${CUDA_VISIBLE_DEVICES:-0}: $mode, seed $seed, shape $shape, $STEPS steps, from step $resume"
  while :; do
    "$PY" bounded_state_rl.py rl --mode "$mode" --m 25 --adapter "$ADAPTER" --out "ckpt/$name" --seed "$seed" \
        --shape "$shape" --steps "$STEPS" --eval_every 25 --n_lo 24 --n_hi 32 --resume_step "$resume" >> "$log" 2>&1 \
      && { echo "$(ts) RL $name finished"; touch "$LOG/$name.finished"; return 0; }
    if grep -q '"aborted"' "$log"; then
      echo "$(ts) RL $name stopped by its guardrail (a result, not a crash): $(grep '"aborted"' "$log" | tail -1)"
      touch "$LOG/$name.finished"; return 0
    fi
    tries=$((tries + 1))
    if [ $tries -gt 2 ]; then echo "$(ts) RL $name crashed 3 times, giving up. Last lines:"; tail -5 "$log"; return 1; fi
    resume=$(last_ckpt "$name")
    trim_log "$log" "$resume"
    echo "$(ts) RL $name crashed (attempt $tries), resuming from step $resume. Error:"; grep -E "Error|error" "$log" | tail -2
  done
}

ev() {  # name adapter eval-args... : one evaluation, skipped if already done
  local name=$1 adapter=$2; shift 2
  [ -f "$LOG/$name.done" ] && return 0
  rm -f "$LOG/transcripts_$name.jsonl"
  echo "$(ts) eval $name started"
  if "$PY" bounded_state_rl.py eval --adapter "$adapter" --n "$NEVAL" --transcripts "$LOG/transcripts_$name.jsonl" "$@" \
       > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "$(ts) eval $name done: $(grep '^overall' "$LOG/$name.log" | tr '\n' ' ')"
  else
    echo "$(ts) eval $name FAILED, see $LOG/$name.log"
  fi
}

ckpt_steps() {  # name : prints "best last" checkpoint steps. best = highest held-out acc on 32-step programs (then 16)
  "$PY" - "$LOG/$1.log" "ckpt/$1" <<'EOF'
import json, os, re, sys
log, ck = sys.argv[1], sys.argv[2]
ev = [json.loads(l) for l in open(log, encoding="utf-8") if l.startswith("{") and '"eval"' in l]
ev = [e for e in ev if e["step"] > 0 and os.path.isdir(f"{ck}/step{e['step']}")]
steps = sorted(int(m.group(1)) for d in os.listdir(ck) if (m := re.fullmatch(r"step(\d+)", d))) if os.path.isdir(ck) else []
if not ev or not steps:
    print("none none")
else:
    best = max(ev, key=lambda e: (e["eval"]["acc_N32"], e["eval"]["acc_N16"], e["step"]))["step"]
    print(best, steps[-1])
EOF
}

after_rl() {  # name mode : evaluate the best and the last checkpoint of one RL run
  local name=$1 mode=$2 best last
  read -r best last < <(ckpt_steps "$name")
  if [ "$best" = none ]; then echo "$(ts) $name has no evaluated checkpoint, skipping after-RL evals"; return; fi
  echo "$(ts) $name: best checkpoint step $best, last step $last"
  ev "after_${name}_best" "ckpt/$name/step$best" --mode "$mode" --m 25
  [ "$mode" != full ] && ev "after_${name}_best_oracle_full" "ckpt/$name/step$best" --mode "$mode" --m 25 --oracle full
  [ "$last" != "$best" ] && ev "after_${name}_last" "ckpt/$name/step$last" --mode "$mode" --m 25
}

analysis() {
  "$PY" step10_analysis.py "$LOG" "$OUT" > "$LOG/analysis.log" 2>&1 && echo "$(ts) analysis updated in $OUT" \
    || echo "$(ts) analysis FAILED, see $LOG/analysis.log"
}

slot_worker() {  # gpu job... : runs its RL jobs one after another
  local gpu=$1 job name mode seed shape; shift
  for job in "$@"; do
    IFS=: read -r name mode seed shape <<< "$job"
    [ -f "$LOG/$name.finished" ] && continue
    if [ "$(date +%s)" -gt "$LAST_START_TS" ] && [ ! -d "ckpt/$name" ]; then
      echo "$(ts) RL $name SKIPPED: not started before $LAST_START"; touch "$LOG/$name.skipped"; continue
    fi
    CUDA_VISIBLE_DEVICES=$gpu rl_run "$name" "$mode" "$seed" "$shape" || touch "$LOG/$name.failed"
  done
}

eval_worker() {  # before-RL evals, then evaluates each RL run as soon as it finishes
  local item job name mode seed shape slots_done
  for item in "${BEFORE[@]}"; do
    # shellcheck disable=SC2086
    ev "${item%%|*}" "$ADAPTER" ${item#*|}
  done
  echo "$(ts) before-RL evaluations finished"
  analysis
  while :; do
    slots_done=0; [ -f "$LOG/SLOTS_DONE" ] && slots_done=1
    for job in "${JOBS[@]}"; do
      IFS=: read -r name mode seed shape <<< "$job"
      if [ -f "$LOG/$name.finished" ] && [ ! -f "$LOG/$name.evaluated" ]; then
        after_rl "$name" "$mode"; touch "$LOG/$name.evaluated"; analysis
      fi
    done
    [ $slots_done = 1 ] && break
    sleep "$POLL"
  done
}

background() {
  LAST_START_TS=$(to_epoch "$LAST_START") || { echo "bad LAST_START: $LAST_START"; exit 1; }
  NGPU=$(nvidia-smi -L | wc -l)
  [ "$NGPU" -ge 2 ] && JOBS+=("${MORE_JOBS[@]}")
  local S=$((RL_SLOTS * NGPU)) s i pids=() sub
  echo "$(ts) ===== pipeline started: $NGPU GPU(s), $S RL slots, STEPS=$STEPS NEVAL=$NEVAL, no RL start after $LAST_START"
  echo "$STEPS" > "$LOG/STEPS"
  printf '%s\n' "${JOBS[@]}" > "$LOG/JOBS"
  rm -f "$LOG"/*.skipped "$LOG/SLOTS_DONE" "$LOG/ALL_DONE"
  if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "$(ts) no $ADAPTER: training the shared warm-up first (about 30 min)"
    "$PY" bounded_state_rl.py sft --mode shared --out "$ADAPTER" --steps 600 > "$LOG/sft_shared.log" 2>&1 \
      || { echo "$(ts) warm-up FAILED, see $LOG/sft_shared.log"; exit 1; }
    echo "$(ts) warm-up done. Sanity check before any RL: learned-100 on 20 programs of 16 steps"
    "$PY" bounded_state_rl.py eval --adapter "$ADAPTER" --mode learned --m 100 --n 20 --Ns 16 > "$LOG/warmup_check.log" 2>&1
    local acc
    acc=$(grep '^overall' "$LOG/warmup_check.log" | awk '{print $2}' | tail -1)
    echo "$(ts) warm-up check: accuracy ${acc:-none} (Mia's warm-up scored 0.96 here; required >= 0.70)"
    if ! "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.7 else 1)" "${acc:-0}"; then
      echo "$(ts) STOPPED: the new warm-up is not good enough to start RL from. See $LOG/warmup_check.log"
      exit 1
    fi
  fi
  cp -n results/run_logs/rl_*.log "$LOG/" 2>/dev/null   # round-1 logs, so the analysis draws both rounds

  for ((s = 0; s < S; s++)); do
    sub=()
    for ((i = s; i < ${#JOBS[@]}; i += S)); do sub+=("${JOBS[$i]}"); done
    slot_worker $((s % NGPU)) "${sub[@]}" &
    pids+=($!)
    sleep "$STAGGER"   # stagger model loading
  done
  CUDA_VISIBLE_DEVICES=$((NGPU - 1)) eval_worker &
  local E=$!
  wait "${pids[@]}"
  touch "$LOG/SLOTS_DONE"
  echo "$(ts) all RL slots done"
  wait $E
  analysis
  echo "$(ts) ===== ALL DONE. Results: $OUT"
  touch "$LOG/ALL_DONE"
}

# ------------------------------------------------------------------------------------------------------------------
if [ "${1:-}" = __background ]; then
  background
  exit 0
fi

die() { echo; echo "STOPPED: $*"; exit 1; }
if [ -f "$LOG/pipeline.pid" ] && kill -0 "$(cat "$LOG/pipeline.pid")" 2>/dev/null; then
  die "a pipeline is already running (pid $(cat "$LOG/pipeline.pid")). Watch it with: bash status.sh"
fi
to_epoch "$LAST_START" > /dev/null || die "cannot read LAST_START=$LAST_START (use e.g. 2026-12-16T11:00-05:00)"
echo "== RL runs will not START after $LAST_START"
echo "== 1/5 python packages"
"$PY" -c "import torch, transformers, peft, matplotlib" 2>/dev/null || pip install -q torch transformers peft matplotlib \
  || die "pip install failed"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))" || die "no GPU visible"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

echo "== 2/5 selftest (CPU logic: memory rules, metrics, oracles, corruption)"
"$PY" bounded_state_rl.py selftest || die "selftest failed"

SMOKE_ADAPTER=()
if [ -f "$ADAPTER/adapter_config.json" ]; then
  SMOKE_ADAPTER=(--adapter "$ADAPTER")
  echo "== 3/5 found $ADAPTER"
else
  echo "== 3/5 $ADAPTER NOT FOUND: the background job trains it first (+~30 min). Copy Mia's instead if you can:"
  echo "        scp -r <her box>:<path>/ckpt/shared ckpt/   and run this script again."
fi

if [ "$SKIP_SMOKE" = 1 ]; then
  echo "== 4/5 smoke test skipped"
else
  echo "== 4/5 smoke test: 1 RL step on 32-step programs (worst-case length; ~3-6 min) + a 2-program eval"
  "$PY" bounded_state_rl.py rl --mode learned --m 25 "${SMOKE_ADAPTER[@]}" --out ckpt/_smoke --steps 1 --n_lo 32 --n_hi 32 \
      --shape 0.1 > "$LOG/smoke_rl.log" 2>&1 || { tail -20 "$LOG/smoke_rl.log"; die "RL smoke test failed (log: $LOG/smoke_rl.log)"; }
  "$PY" - "$LOG/smoke_rl.log" "$STEPS" "$RL_SLOTS" <<'EOF'
import json, sys
rec = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"step": 1,')][-1]
sec, mem = rec.get("t_act", 0) + rec.get("t_learn", 0), rec.get("gpu_mem_gb")
print(f"   1 step on 32-step programs: generate {rec.get('t_act')} s + learn {rec.get('t_learn', 0)} s, "
      f"peak GPU memory {mem} GB, reward {rec['reward']:.2f}")
print(f"   rough length of one {sys.argv[2]}-step run: {int(sys.argv[2]) * sec / 3600:.1f} h alone on the GPU "
      f"(24-32-step programs, plus ~5 min per held-out check; runs share the GPU, so allow more)")
if mem and int(sys.argv[3]) * mem + 12 > 78:
    print(f"   WARNING: {sys.argv[3]} RL runs x {mem} GB + evals may not fit in 80 GB. Consider RL_SLOTS=1.")
EOF
  "$PY" bounded_state_rl.py eval --mode learned --m 25 "${SMOKE_ADAPTER[@]}" --n 2 --Ns 8 --oracle full --corrupt needed \
      > "$LOG/smoke_eval.log" 2>&1 || { tail -20 "$LOG/smoke_eval.log"; die "eval smoke test failed"; }
  rm -rf ckpt/_smoke
fi

echo "== 5/5 launching the pipeline in the background"
nohup setsid bash "$0" __background >> "$LOG/pipeline.log" 2>&1 < /dev/null &
echo $! > "$LOG/pipeline.pid"
sleep 2
echo
echo "Running (pid $(cat "$LOG/pipeline.pid")). Safe to close this terminal."
echo "  progress:   bash status.sh"
echo "  pipeline:   tail -f $LOG/pipeline.log"
echo "  results:    $OUT/  (tables + figures, updated as runs finish)"
