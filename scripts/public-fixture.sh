#!/usr/bin/env bash
# Resolve CREATURE and TRAIN_DATA for the benchmark scripts (issue #363).
#
# Sourced, not run. With neither variable set, both point at a small made-up
# creature and its matching corpus, generated on first use, so every benchmark
# runs from a clean clone. Set both to measure a creature of your own: one
# without the other would pair a creature with records of the wrong width.
#
# The fixture is generated beside its final path and moved into place, so an
# interrupted run never leaves half a corpus behind; the next run overwrites
# the partial one.

use_public_fixture_by_default() {
  local scripts_dir fixture
  scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  fixture="${FIXTURE_DIR:-.lamarck-fixture}"

  if [[ -n "${CREATURE:-}" && -n "${TRAIN_DATA:-}" ]]; then
    return 0
  fi
  if [[ -n "${CREATURE:-}" || -n "${TRAIN_DATA:-}" ]]; then
    echo "public-fixture: set both CREATURE and TRAIN_DATA, or neither" >&2
    return 1
  fi

  if [[ ! -d "$fixture" ]]; then
    echo "public-fixture: generating the made-up creature and corpus in $fixture" >&2
    python3 "$scripts_dir/synthetic-cohort-fixture.py" --out "$fixture.partial" \
      --inputs 8 --hidden 16,16 --records 20000 --seed 1 || return 1
    mv "$fixture.partial" "$fixture" || return 1
  fi

  CREATURE="$fixture/creature.json"
  TRAIN_DATA="$fixture/data"
}
