#!/usr/bin/env bash
# Final runs, one command. On the GPU box, inside bounded_state/:
#
#   bash run_final.sh              # checks (~10 min, watch them), then everything else runs in the background
#   bash status.sh                 # progress, ETA, latest held-out accuracy, GPU memory (any time)
#
# What runs (all from the shared warm-up checkpoint ckpt/shared):
#   lane A  RL learned-25, no shaping      (round 2: programs of 24-32 steps, seed 0)
#   lane B  RL learned-25, shaping 0.1     (same, + small resumption reward)
#   lane C  evaluations before RL, 100 programs per length: learned-25 own memory / full-state oracle / needed-only
#           oracle, learned-100 own memory / corrupted needed register / corrupted unneeded register, tail-25, full
#   then    after-RL evaluations of the best and the last checkpoint of A and B, and step10_analysis.py
#   EXTRA=1 also queues seed-1 runs of A and B afterwards (overnight).
#
# Settings can be changed with environment variables, e.g.  STEPS=75 bash run_final.sh
# A crashed RL run is resumed from its last 25-step checkpoint (twice at most). A run stopped by a guardrail is a
# result, not a crash: it is not restarted.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
STEPS=${STEPS:-100}
NEVAL=${NEVAL:-100}
EXTRA=${EXTRA:-0}
ADAPTER=${ADAPTER:-ckpt/shared}
LOG=gpu_results/logs
OUT=gpu_results/analysis
mkdir -p "$LOG" "$OUT" ckpt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
ts() { date "+%a %H:%M"; }

# ------------------------------------------------------------------------------------------------------------------
rl_run() {  # name seed shape : one RL run, resumed after a crash
  local name=$1 seed=$2 shape=$3 log=$LOG/$1.log tries=0 resume=0
  [ -f "$LOG/$name.start" ] || date +%s > "$LOG/$name.start"
  echo "$(ts) RL $name started (seed $seed, shape $shape, $STEPS steps)"
  while :; do
    "$PY" bounded_state_rl.py rl --mode learned --m 25 --adapter "$ADAPTER" --out "ckpt/$name" --seed "$seed" \
        --shape "$shape" --steps "$STEPS" --eval_every 25 --n_lo 24 --n_hi 32 --resume_step "$resume" >> "$log" 2>&1 \
      && { echo "$(ts) RL $name finished"; touch "$LOG/$name.finished"; return 0; }
    if grep -q '"aborted"' "$log"; then
      echo "$(ts) RL $name stopped by its guardrail (a result, not a crash): $(grep '"aborted"' "$log" | tail -1)"
      touch "$LOG/$name.finished"; return 0
    fi
    tries=$((tries + 1))
    if [ $tries -gt 2 ]; then echo "$(ts) RL $name crashed 3 times, giving up. Last lines:"; tail -5 "$log"; return 1; fi
    resume=$(ls -d ckpt/"$name"/step[0-9]* 2>/dev/null | grep -E 'step[0-9]+$' | sed 's/.*step//' | sort -n | tail -1)
    resume=${resume:-0}
    # drop log lines of steps after the checkpoint we resume from, so no step is counted twice
    "$PY" - "$log" "$resume" <<'EOF'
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

after_rl() {  # name : evaluate the best and the last checkpoint of one RL run
  local name=$1 best last
  read -r best last < <(ckpt_steps "$name")
  if [ "$best" = none ]; then echo "$(ts) $name has no evaluated checkpoint, skipping after-RL evals"; return; fi
  echo "$(ts) $name: best checkpoint step $best, last step $last"
  ev "after_${name}_best" "ckpt/$name/step$best" --mode learned --m 25
  ev "after_${name}_best_oracle_full" "ckpt/$name/step$best" --mode learned --m 25 --oracle full
  [ "$last" != "$best" ] && ev "after_${name}_last" "ckpt/$name/step$last" --mode learned --m 25
}

analysis() {
  echo "$(ts) analysis"
  "$PY" step10_analysis.py "$LOG" "$OUT" > "$LOG/analysis.log" 2>&1 && echo "$(ts) analysis written to $OUT" \
    || echo "$(ts) analysis FAILED, see $LOG/analysis.log"
}

background() {
  echo "$(ts) ===== pipeline started: STEPS=$STEPS NEVAL=$NEVAL EXTRA=$EXTRA ADAPTER=$ADAPTER"
  echo "$STEPS" > "$LOG/STEPS"
  if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "$(ts) no $ADAPTER: training the shared warm-up first (about 30 min)"
    "$PY" bounded_state_rl.py sft --mode shared --out "$ADAPTER" --steps 600 > "$LOG/sft_shared.log" 2>&1 \
      || { echo "$(ts) warm-up FAILED, see $LOG/sft_shared.log"; exit 1; }
    echo "$(ts) warm-up done"
  fi
  cp -n results/run_logs/rl_*.log "$LOG/" 2>/dev/null   # round-1 logs, so the analysis draws both rounds

  rl_run rl2_learned_s0 0 0 >> "$LOG/pipeline.log" 2>&1 &
  A=$!
  sleep 60   # stagger start-up (model loading) a little
  rl_run rl2_learned_s0_shape 0 0.1 >> "$LOG/pipeline.log" 2>&1 &
  B=$!
  (
    ev eval2_learned_25                   "$ADAPTER" --mode learned --m 25
    ev eval2_learned_25_oracle_full       "$ADAPTER" --mode learned --m 25 --oracle full
    ev eval2_learned_25_oracle_needed     "$ADAPTER" --mode learned --m 25 --oracle needed
    ev eval2_learned_25_oracle_budget     "$ADAPTER" --mode learned --m 25 --oracle budget
    ev eval2_learned_100                  "$ADAPTER" --mode learned --m 100
    ev eval2_learned_100_corrupt_needed   "$ADAPTER" --mode learned --m 100 --corrupt needed
    ev eval2_learned_100_corrupt_unneeded "$ADAPTER" --mode learned --m 100 --corrupt unneeded
    ev eval2_tail_25                      "$ADAPTER" --mode tail --m 25
    ev eval2_full                         "$ADAPTER" --mode full
    echo "$(ts) before-RL evaluations finished"
  ) >> "$LOG/pipeline.log" 2>&1 &
  C=$!
  wait $A $B $C
  analysis
  after_rl rl2_learned_s0 &
  after_rl rl2_learned_s0_shape &
  wait
  analysis
  echo "$(ts) ===== MAIN RESULTS DONE: $OUT"
  touch "$LOG/MAIN_DONE"

  if [ "$EXTRA" = 1 ]; then
    rl_run rl2_learned_s1 1 0 &
    sleep 60
    rl_run rl2_learned_s1_shape 1 0.1 &
    wait
    after_rl rl2_learned_s1 &
    after_rl rl2_learned_s1_shape &
    wait
    analysis
    echo "$(ts) ===== EXTRA (seed 1) DONE"
  fi
  touch "$LOG/ALL_DONE"
}

# ------------------------------------------------------------------------------------------------------------------
if [ "${1:-}" = __background ]; then
  background
  exit 0
fi

die() { echo; echo "STOPPED: $*"; exit 1; }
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

echo "== 4/5 smoke test: 1 RL step on 32-step programs (worst-case length; ~3-6 min) + a 2-program eval"
"$PY" bounded_state_rl.py rl --mode learned --m 25 "${SMOKE_ADAPTER[@]}" --out ckpt/_smoke --steps 1 --n_lo 32 --n_hi 32 \
    --shape 0.1 > "$LOG/smoke_rl.log" 2>&1 || { tail -20 "$LOG/smoke_rl.log"; die "RL smoke test failed (log: $LOG/smoke_rl.log)"; }
"$PY" - "$LOG/smoke_rl.log" "$STEPS" <<'EOF'
import json, sys
rec = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"step": 1,')][-1]
sec = rec.get("t_act", 0) + rec.get("t_learn", 0)
print(f"   1 step on 32-step programs: generate {rec.get('t_act')} s + learn {rec.get('t_learn', 0)} s, "
      f"peak GPU memory {rec.get('gpu_mem_gb')} GB, reward {rec['reward']:.2f}")
print(f"   rough length of one {sys.argv[2]}-step run: {int(sys.argv[2]) * sec / 3600:.1f} h alone on the GPU "
      f"(24-32-step programs, plus ~5 min per held-out check; two runs + evals share the GPU, so allow more)")
EOF
"$PY" bounded_state_rl.py eval --mode learned --m 25 "${SMOKE_ADAPTER[@]}" --n 2 --Ns 8 --oracle full --corrupt needed \
    > "$LOG/smoke_eval.log" 2>&1 || { tail -20 "$LOG/smoke_eval.log"; die "eval smoke test failed"; }
rm -rf ckpt/_smoke
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

echo "== 5/5 launching the pipeline in the background"
nohup setsid bash "$0" __background >> "$LOG/pipeline.log" 2>&1 < /dev/null &
echo $! > "$LOG/pipeline.pid"
sleep 2
echo
echo "Running (pid $(cat "$LOG/pipeline.pid")). Safe to close this terminal."
echo "  progress:   bash status.sh"
echo "  pipeline:   tail -f $LOG/pipeline.log"
echo "  results:    $OUT/  (tables + figures, after the runs)"
