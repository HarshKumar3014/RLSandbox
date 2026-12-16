#!/usr/bin/env bash
# Evaluations only, from the released shared warm-up (the checkpoint every RL run in the report starts from), on the
# report's evaluation set (--n 50, programs of 8 / 16 / 32 steps, seed 0). No RL. Inside bounded_state/:
#
#   bash run_release_evals.sh          # ~1 h on one A100, two evaluations at a time, in the background
#   tail -f release_evals/logs/pipeline.log
#
# Order = priority: reproduce the report's numbers, then correct-state tests, corruption test, state-budget sweep,
# 64-step programs. Results: release_evals/logs/<name>.log and transcripts_<name>.jsonl. Restart-safe.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
OUT=release_evals/logs
ADAPTER=ckpt/release_shared/warmup_shared
LANES=${LANES:-2}
mkdir -p "$OUT" ckpt/release_shared

EVALS=(  # name | eval arguments
  "rel_learned_25|--mode learned --m 25"                                          # report Table 1: 84 / 80 / 46
  "rel_learned_25_oracle_full|--mode learned --m 25 --oracle full"
  "rel_learned_25_oracle_needed|--mode learned --m 25 --oracle needed"
  "rel_learned_100_corrupt_needed|--mode learned --m 100 --corrupt needed"
  "rel_learned_100_corrupt_unneeded|--mode learned --m 100 --corrupt unneeded"
  "rel_learned_100|--mode learned --m 100"                                        # report Table 1: 98 / 96 / 94
  "rel_tail_50|--mode tail --m 50"
  "rel_learned_50|--mode learned --m 50"
  "rel_tail_200|--mode tail --m 200"
  "rel_learned_25_oracle_budget|--mode learned --m 25 --oracle budget"            # report Table 1: 84 / 84 / 58
  "rel_tail_25|--mode tail --m 25"                                                # report Table 1: 62 / 48 / 34
  "rel_tail_100|--mode tail --m 100"                                              # report Table 1: 98 / 96 / 90
  "rel_full|--mode full"                                                          # report Table 1: 100 / 94 / 86
  "rel_N64_full|--mode full --Ns 64 --max_chunks 20"
  "rel_N64_tail_100|--mode tail --m 100 --Ns 64 --max_chunks 20"
  "rel_N64_learned_100|--mode learned --m 100 --Ns 64 --max_chunks 20"
  "rel_N64_learned_25|--mode learned --m 25 --Ns 64 --max_chunks 20"
)

ts() { date -u +"%a %H:%M"; }

lane() {  # lane index: runs every LANES-th evaluation
  local i item name
  for ((i = $1; i < ${#EVALS[@]}; i += LANES)); do
    item=${EVALS[$i]}; name=${item%%|*}
    [ -f "$OUT/$name.done" ] && continue
    echo "$(ts) $name started" >> "$OUT/pipeline.log"
    rm -f "$OUT/transcripts_$name.jsonl"
    # shellcheck disable=SC2086
    if "$PY" bounded_state_rl.py eval --adapter "$ADAPTER" --n 50 --transcripts "$OUT/transcripts_$name.jsonl" \
         ${item#*|} > "$OUT/$name.log" 2>&1; then
      touch "$OUT/$name.done"
      echo "$(ts) $name done: $(grep '^overall' "$OUT/$name.log" | tr '\n' ' ')" >> "$OUT/pipeline.log"
    else
      echo "$(ts) $name FAILED, see $OUT/$name.log" >> "$OUT/pipeline.log"
    fi
  done
}

if [ "${1:-}" != "__background" ]; then
  if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    curl -sSL -o ckpt/release_shared/warmup_shared.tar.gz \
      https://github.com/HarshKumar3014/RLSandbox/releases/download/bounded-state-rl-v1/warmup_shared.tar.gz \
      && tar xzf ckpt/release_shared/warmup_shared.tar.gz -C ckpt/release_shared \
      || { echo "could not download the released warm-up"; exit 1; }
  fi
  echo "warm-up: $ADAPTER ($(sha256sum ckpt/release_shared/warmup_shared.tar.gz 2>/dev/null | cut -c1-16))"
  "$PY" bounded_state_rl.py selftest || exit 1
  nohup setsid bash "$0" __background > /dev/null 2>&1 &
  echo "running in the background (pid $!). Progress: tail -f $OUT/pipeline.log"
  exit 0
fi

echo "$(ts) ===== release evals started: ${#EVALS[@]} evaluations, $LANES at a time, adapter $ADAPTER, --n 50" >> "$OUT/pipeline.log"
pids=()
for ((l = 0; l < LANES; l++)); do lane "$l" & pids+=($!); sleep 20; done
wait "${pids[@]}"
echo "$(ts) ===== ALL DONE ($(ls "$OUT"/*.done 2>/dev/null | wc -l) of ${#EVALS[@]} finished)" >> "$OUT/pipeline.log"
