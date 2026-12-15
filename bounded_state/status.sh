#!/usr/bin/env bash
# Progress of run_final.sh: RL steps done + ETA, latest held-out check, finished evaluations, GPU memory.
cd "$(dirname "$0")"
LOG=gpu_results/logs
PY=${PY:-python}
STEPS=$(cat "$LOG/STEPS" 2>/dev/null || echo 100)

echo "== RL runs (target $STEPS steps)"
for f in "$LOG"/rl2_*.log; do
  [ -f "$f" ] || { echo "   none started yet"; break; }
  "$PY" - "$f" "$STEPS" <<'EOF'
import json, os, sys, time
path, total = sys.argv[1], int(sys.argv[2])
name = os.path.basename(path)[:-4]
recs = []
for line in open(path, encoding="utf-8"):
    if line.startswith("{"):
        try:
            recs.append(json.loads(line))
        except ValueError:
            pass
train = [r for r in recs if "reward" in r]
evals = [r for r in recs if "eval" in r]
step = train[-1]["step"] if train else 0
start_f = path[:-4] + ".start"
done = os.path.exists(path[:-4] + ".finished")
msg = f"   {name:<24} step {step:>3}/{total}"
if os.path.exists(start_f) and step:
    el = time.time() - float(open(start_f).read())
    msg += f"  elapsed {el / 3600:.1f} h"
    if not done:
        msg += f"  ETA ~{el / step * (total - step) / 3600:.1f} h"
if train:
    last = train[-10:]
    msg += f"  | train reward (last 10) {sum(r['reward'] for r in last) / len(last):.2f}"
    msg += f"  resets/episode {sum(r.get('mean_resets', 0) for r in last) / len(last):.1f}"
if any('"aborted"' in json.dumps(r) for r in recs):
    msg += "  | STOPPED BY GUARDRAIL"
elif done:
    msg += "  | finished"
print(msg)
if evals:
    e = evals[-1]["eval"]
    print(f"   {'':<24} held-out @ step {evals[-1]['step']}: acc N8/16/32 = "
          f"{e['acc_N8']:.2f} / {e['acc_N16']:.2f} / {e['acc_N32']:.2f}   note tokens N32 = {e['carried_tok_N32']}"
          f"   empty notes N32 = {e.get('empty_carry_N32', float('nan')):.0%}   (start: acc N32 {evals[0]['eval']['acc_N32']:.2f}, "
          f"note tokens {evals[0]['eval']['carried_tok_N32']})")
EOF
done

echo "== evaluations finished (accuracy at N = 8 / 16 / 32)"
for f in "$LOG"/*.done; do
  [ -f "$f" ] || { echo "   none yet"; break; }
  n=${f%.done}
  printf "   %-46s %s\n" "$(basename "$n")" "$(grep '^overall' "$n.log" | awk '{print $2}' | tr '\n' ' ')"
done

echo "== pipeline (last lines of $LOG/pipeline.log)"
tail -n 6 "$LOG/pipeline.log" 2>/dev/null | sed 's/^/   /'
[ -f "$LOG/MAIN_DONE" ] && echo "   >>> MAIN RESULTS DONE: gpu_results/analysis/"
[ -f "$LOG/ALL_DONE" ] && echo "   >>> ALL DONE"
echo "== GPU"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/   /'
