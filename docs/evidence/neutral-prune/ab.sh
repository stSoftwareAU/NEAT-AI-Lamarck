#!/usr/bin/env bash
# Paired A/B for issue #305: equal elapsed budget, identical incumbent/data/seed.
# Usage: ab.sh <lamarck> <rust_scorer> <workdir> <budget-seconds> <seed>...
# Setup (fresh workdir): python3 -I gen.py <workdir>   # writes data/ and creature.json
# Replay: ab.sh <lamarck built from this branch (or 11204dd)> <rust_scorer> <workdir> 120 1 2 3
# Pre-trained replay: train gen.py's creature.json for 600 s (--seed 305 --candidates 24),
#   copy that best.json over creature.json, then ab.sh <lamarck> <rust_scorer> <workdir> 240 1 2 3
# Two-incumbent replay (third A/B): train two workdirs with --seed 305 and --seed 306, then ab.sh ... 240 1 2 3 4 in each.
set -euo pipefail
L=$1; S=$2; W=$3; BUDGET=$4; shift 4
export NEAT_SCORER_GPU=off
cd "$W"
mkdir -p runs
for seed in "$@"; do
  pids=()
  for arm in off on; do
    flag=(); [ "$arm" = on ] && flag=(--neutral-prune)
    "$L" creature.json data --scorer "$S" --output-dir "runs/s$seed-$arm" \
      --timeout-seconds "$BUDGET" --candidates 24 --seed "$seed" "${flag[@]}" \
      < /dev/null > "runs/s$seed-$arm.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      echo "seed $seed: a Lamarck arm failed; pair is invalid (see runs/s$seed-*.log)" >&2
      exit 1
    fi
  done
  for arm in off on; do
    printf 's%s %s ' "$seed" "$arm"
    "$S" --gpu off "runs/s$seed-$arm/best.json" data | python3 -I -c 'import json,sys; d=json.load(sys.stdin); print(d["score"], d["error"], d["synapseCount"])'
  done
done
