#!/usr/bin/env bash
# Paired production benchmark for the scorer's cohort mode (issue #306).
#
# Arms (exclusive box time — never run two at once; run in this order per seed):
#   off     — --scorer-cohort off: scorer directory mode on every call (today)
#   screen  — --scorer-cohort screen: cohort mode on screen subsample calls only;
#             promote, Phase-0 and every full-corpus call stay on directory mode
#   all     — --scorer-cohort all: cohort mode on every scorer call
#
# Needs NEAT-AI-scorer v1.1.117+ for the screen and all arms (an older scorer
# rejects the unknown flag and the call fails loudly). Acceptance policy is the
# same in every arm.
#
# Pairing: the same --seed across all three arms, so the focus stream and the
# candidate batch start identical. Repeats (SEEDS) are required: on a creature
# where accepts are rare, one trio is an anecdote.
#
# Gate metrics: scoreImprovementPerWallHour from `neat_ai_lamarck report`
# (full-corpus anchored; unavailable under --skip-phase0 — do not pass it), the
# wall seconds each arm took, and the cohort tally: the run's final
# `scorer cohort mode` line plus the count of `[cohort] hosted` and
# `[cohort] fallback` lines forwarded from the scorer. An arm whose calls all
# fell back measured nothing about cohort mode.
#
# CREATURE / TRAIN_DATA default to the public synthetic fixture. Generate it first:
#   python3 scripts/synthetic-cohort-fixture.py --out .lamarck-scorer-cohort/fixture
# Override CREATURE / TRAIN_DATA to benchmark a different creature and corpus.
#
# Usage:
#   scripts/run-scorer-cohort-ab.sh [arm ...]
#   SEEDS="1 2 3" ARM_SECONDS=2700 scripts/run-scorer-cohort-ab.sh
set -euo pipefail

LAMARCK="${LAMARCK:-./target/release/neat_ai_lamarck}"
CREATURE="${CREATURE:-.lamarck-scorer-cohort/fixture/creature.json}"
TRAIN_DATA="${TRAIN_DATA:-.lamarck-scorer-cohort/fixture/data}"
SCORER="${SCORER:-../NEAT-AI-scorer/target/release/rust_scorer}"
OUT_DIR="${OUT_DIR:-.lamarck-scorer-cohort}"

ARM_SECONDS="${ARM_SECONDS:-2700}"
SEEDS="${SEEDS:-1 2 3}"

die() {
  echo "run-scorer-cohort-ab: $*" >&2
  exit 1
}

[[ -x "$LAMARCK" ]] || die "lamarck binary not executable: $LAMARCK (cargo build --release)"
[[ -x "$SCORER" ]] || die "scorer binary not executable: $SCORER"
[[ -f "$CREATURE" ]] || die "creature not found: $CREATURE (generate the public fixture with: python3 scripts/synthetic-cohort-fixture.py --out .lamarck-scorer-cohort/fixture)"
[[ -d "$TRAIN_DATA" ]] || die "training-data directory not found: $TRAIN_DATA"

mkdir -p "$OUT_DIR"

load_average() {
  uptime | sed -e 's/.*load averages*: //'
}

# Populate COMMON_ARGS (bash 3 compatible — macOS /bin/bash has no mapfile).
COMMON_ARGS=()
set_common_args() {
  local seed="$1"
  COMMON_ARGS=(
    --scorer "$SCORER"
    --timeout-seconds "$ARM_SECONDS"
    --candidates 100
    --seed "$seed"
    --focus-policy weighted
    --screen-sample-rate 0.05
    --screen-promote-threshold 1e-6
    --quick --quick-sample-records 25000
  )
}

# grep -c prints 0 but exits 1 on no match; keep set -e happy.
count_lines() {
  local pattern="$1"
  local file="$2"
  grep -c -- "$pattern" "$file" || true
}

run_arm() {
  local name="$1"
  local seed="$2"
  local dir="$OUT_DIR/${name}-seed${seed}"
  rm -rf "$dir"
  mkdir -p "$dir"

  echo "=== arm $name seed=$seed — load before: $(load_average)"
  date -u +"start %Y-%m-%dT%H:%M:%SZ" | tee "$dir/timing.txt"
  echo "loadBefore: $(load_average)" >>"$dir/timing.txt"
  echo "seed: $seed" >>"$dir/timing.txt"

  set_common_args "$seed"
  local started="$SECONDS"
  "$LAMARCK" "$CREATURE" "$TRAIN_DATA" \
    --output-dir "$dir" \
    "${COMMON_ARGS[@]}" \
    --scorer-cohort "$name" 2>&1 | tee "$dir/run.log"
  {
    echo "wallSeconds: $((SECONDS - started))"
    date -u +"end %Y-%m-%dT%H:%M:%SZ"
    echo "loadAfter: $(load_average)"
  } >>"$dir/timing.txt"

  [[ -f "$dir/experiments.jsonl" ]] || die "arm $name seed=$seed produced no journal"
  "$LAMARCK" report "$dir/experiments.jsonl" >"$dir/report.json"

  {
    echo "hostedLines: $(count_lines '\[cohort\] hosted' "$dir/run.log")"
    echo "fallbackLines: $(count_lines '\[cohort\] fallback' "$dir/run.log")"
    echo "summary: $(grep -- 'scorer cohort mode' "$dir/run.log" | tail -n 1 || true)"
  } >"$dir/cohort-summary.txt"
  echo "=== arm $name seed=$seed done — report: $dir/report.json"
}

# One row per arm directory: wall seconds, score improvement per wall hour,
# hosted and fallback line counts. Fields come from files run_arm wrote.
print_table() {
  echo
  printf '%-6s %-8s %10s %16s %8s %9s\n' seed arm wall_s score/wall-hr hosted fallback
  local seed arm dir wall perhour hosted fallback
  for seed in $SEEDS; do
    for arm in "${arms[@]}"; do
      dir="$OUT_DIR/${arm}-seed${seed}"
      [[ -f "$dir/cohort-summary.txt" ]] || continue
      wall="$(sed -n 's/^wallSeconds: //p' "$dir/timing.txt")"
      perhour="$(python3 -c 'import json,sys
v=json.load(open(sys.argv[1])).get("scoreImprovementPerWallHour")
print("unavailable" if v is None else "%.6g" % v)' "$dir/report.json")"
      hosted="$(sed -n 's/^hostedLines: //p' "$dir/cohort-summary.txt")"
      fallback="$(sed -n 's/^fallbackLines: //p' "$dir/cohort-summary.txt")"
      printf '%-6s %-8s %10s %16s %8s %9s\n' \
        "$seed" "$arm" "$wall" "$perhour" "$hosted" "$fallback"
      sed -n 's/^summary: /        /p' "$dir/cohort-summary.txt"
    done
  done
}

arms=("$@")
if [[ ${#arms[@]} -eq 0 ]]; then
  arms=(off screen all)
fi

for arm in "${arms[@]}"; do
  case "$arm" in
    off | screen | all) ;;
    *) die "unknown arm: $arm (off|screen|all)" ;;
  esac
done

for seed in $SEEDS; do
  for arm in "${arms[@]}"; do
    run_arm "$arm" "$seed"
  done
done

print_table
echo
echo "All requested arms finished under $OUT_DIR"
