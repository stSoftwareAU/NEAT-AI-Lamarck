#!/usr/bin/env bash
# WHAT: the benchmark scripts run on the made-up creature by default (issue #363).
#
# Runs all five from an empty directory with stand-in binaries, so it needs no
# build: it proves which creature and corpus reach the optimiser, not what the
# optimiser does with them.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
cd "$WORK"

fail() {
  echo "FAIL $*" >&2
  exit 1
}

# Stand-in optimiser: notes its creature and corpus, and writes the files the
# scripts read back.
cat >lamarck <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == report ]]; then
  echo '{}'
  exit 0
fi
echo "$1 $2" >>"$CALLS"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) dir="$2" ;;
    --seed) seed="$2" ;;
    --strategy-priors-path) echo '{}' >"$2" ;;
    --focus-neuron) grep -q "\"uuid\": \"$2\"" "$creature" ;;
    *.json) creature="$1" ;;
  esac
  shift
done
echo "{\"record\":\"runHeader\",\"seed\":$seed}" >"$dir/experiments.jsonl"
STUB
printf '#!/usr/bin/env bash\n' >scorer
chmod +x lamarck scorer
export LAMARCK=./lamarck SCORER=./scorer CALLS="$WORK/calls" SEEDS=1
unset CREATURE TRAIN_DATA FIXTURE_DIR OUT_DIR

run() {
  : >"$CALLS"
  "$SCRIPT_DIR/$1" "${@:2}" >run.log 2>&1
}

expect_calls() {
  local label="$1" want="$2"
  [[ -s "$CALLS" ]] || fail "$label: the optimiser was never run"
  [[ "$(sort -u "$CALLS")" == "$want" ]] ||
    fail "$label: ran on '$(sort -u "$CALLS")', expected '$want'"
  echo "OK   $label"
}

FIXTURE=".lamarck-fixture/creature.json .lamarck-fixture/data"
for script in run-failed-cache-economics.sh run-screen-threshold-ab.sh \
  run-strategy-allocation-ab.sh run-strategy-priors-ab.sh; do
  run "$script" || fail "$script: $(cat run.log)"
  expect_calls "$script defaults to the made-up creature" "$FIXTURE"
done
run run-followup-economics.sh output-focus backprop-step batch-size multi-seed \
  output-neuron backprop-cap candidate-quotas focus-count promote-gate ||
  fail "run-followup-economics.sh: $(cat run.log)"
expect_calls "run-followup-economics.sh, every arm, defaults to the made-up creature" "$FIXTURE"

# 8 inputs and 1 output, 4 bytes each, 20000 records.
size="$(wc -c <.lamarck-fixture/data/0.bin | tr -d ' ')"
[[ "$size" -eq 720000 ]] || fail "corpus is $size bytes, expected 720000"
echo "OK   the corpus matches the creature's width"

mkdir mine
cp .lamarck-fixture/creature.json mine/creature.json
CREATURE=mine/creature.json TRAIN_DATA=mine run run-screen-threshold-ab.sh ||
  fail "own creature: $(cat run.log)"
expect_calls "CREATURE and TRAIN_DATA together replace the default" "mine/creature.json mine"

for one in CREATURE=mine/creature.json TRAIN_DATA=mine; do
  if (export "${one?}" && run run-screen-threshold-ab.sh); then
    fail "${one%%=*} alone was accepted"
  fi
  grep -q "set both CREATURE and TRAIN_DATA" run.log || fail "${one%%=*} alone: $(cat run.log)"
  [[ ! -s "$CALLS" ]] || fail "${one%%=*} alone still ran the optimiser"
  echo "OK   ${one%%=*} alone is refused"
done
