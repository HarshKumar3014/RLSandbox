#!/usr/bin/env bash
# Progress of run_final.sh: every queued RL run (state, steps, ETA, latest held-out check), finished evaluations,
# the last pipeline messages and GPU memory.
cd "$(dirname "$0")"
LOG=gpu_results/logs
PY=${PY:-python}
STEPS=$(cat "$LOG/STEPS" 2>/dev/null || echo 100)
[ -f "$LOG/JOBS" ] || { echo "pipeline not started yet (no $LOG/JOBS)"; exit 0; }

if [ -f "$LOG/sft_shared.log" ]; then
  if [ -f ckpt/shared/adapter_config.json ]; then
    echo "== warm-up: trained. $(grep 'warm-up check' "$LOG/pipeline.log" | tail -1 | cut -c11-)"
  else
    echo "== warm-up training (600 steps): $(grep sft_loss "$LOG/sft_shared.log" | tail -1)"
  fi
fi
echo "== RL queue (target $STEPS steps each; priority order)"
while IFS=: read -r name mode seed shape; do
  "$PY" - "$LOG" "$name" "$STEPS" <<'EOF'
import json, os, sys, time
log, name, total = sys.argv[1], sys.argv[2], int(sys.argv[3])
path, f = f"{log}/{name}.log", lambda ext: os.path.exists(f"{log}/{name}.{ext}")
recs = []
if os.path.exists(path):
    for line in open(path, encoding="utf-8"):
        if line.startswith("{"):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
train = [r for r in recs if "reward" in r]
evals = [r for r in recs if "eval" in r]
step = train[-1]["step"] if train else 0
aborted = any("aborted" in r for r in recs)
state = ("STOPPED BY GUARDRAIL" if aborted else "finished") if f("finished") else \
        "SKIPPED (too late to start)" if f("skipped") else "FAILED" if f("failed") else \
        "running" if os.path.exists(path) else "queued"
if f("evaluated"):
    state += ", evaluated"
msg = f"   {name:<22} {state:<30} step {step:>3}/{total}"
if state == "running" and step and f("start"):
    el = time.time() - float(open(f"{log}/{name}.start").read())
    msg += f"  elapsed {el / 3600:.1f} h  ETA ~{el / step * (total - step) / 3600:.1f} h"
if train:
    last = train[-10:]
    msg += f"  | reward(last 10) {sum(r['reward'] for r in last) / len(last):.2f}"
print(msg)
if evals:
    e, e0 = evals[-1]["eval"], evals[0]["eval"]
    print(f"   {'':<22} held-out @ {evals[-1]['step']}: acc N8/16/32 {e['acc_N8']:.2f}/{e['acc_N16']:.2f}/{e['acc_N32']:.2f}"
          f"  note tokens N32 {e['carried_tok_N32']}  (start: N32 {e0['acc_N32']:.2f}, note {e0['carried_tok_N32']})")
EOF
done < "$LOG/JOBS"

echo "== evaluations finished (accuracy per program length)"
for f in "$LOG"/*.done; do
  [ -f "$f" ] || { echo "   none yet"; break; }
  n=${f%.done}
  printf "   %-46s %s\n" "$(basename "$n")" "$(grep '^overall' "$n.log" | awk '{print $2}' | tr '\n' ' ')"
done

echo "== pipeline (last lines of $LOG/pipeline.log)"
tail -n 6 "$LOG/pipeline.log" 2>/dev/null | sed 's/^/   /'
[ -f "$LOG/ALL_DONE" ] && echo "   >>> ALL DONE: gpu_results/analysis/"
echo "== GPU"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/   /'
