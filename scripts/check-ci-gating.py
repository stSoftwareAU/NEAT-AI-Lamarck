#!/usr/bin/env python3
"""Validate the required CI jobs and their aggregator result mappings."""
from pathlib import Path
import sys

import yaml


def validate(workflow):
    """Reject missing gates, stale dependencies and unwired job results."""
    if not isinstance(workflow, dict) or not isinstance(workflow.get("jobs"), dict):
        raise ValueError("workflow must contain a jobs mapping")
    jobs = workflow["jobs"]
    gates = {"validation", "quality", "security", "shell-checks", "spell-check"}
    for name in gates | {"ci-required"}:
        if not isinstance(jobs.get(name), dict):
            raise ValueError(f"missing gating job: {name}")
    aggregator = jobs["ci-required"]
    needs = aggregator.get("needs")
    if not isinstance(needs, list) or len(needs) != len(gates) or set(needs) != gates:
        raise ValueError("ci-required needs must name the five remaining gating jobs")
    if aggregator.get("if") not in ("always()", "${{ always() }}"):
        raise ValueError("ci-required must run with always()")
    expected = {name.upper().replace("-", "_") + "_RESULT":
                "${{ needs." + name + ".result }}" for name in gates}
    steps = aggregator.get("steps")
    if not isinstance(steps, list) or not any(
        isinstance(step, dict) and step.get("env") == expected
        and isinstance(step.get("run"), str) for step in steps
    ):
        raise ValueError("ci-required result mappings must cover the five gating jobs")


def main():
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else
            Path(__file__).resolve().parent.parent / ".github/workflows/ci.yml")
    try:
        validate(yaml.safe_load(path.read_text()))
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"FAIL CI gating: {error}", file=sys.stderr)
        return 1
    print("CI gating: five jobs wired to ci-required")
    return 0


if __name__ == "__main__":
    sys.exit(main())
