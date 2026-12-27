#!/usr/bin/env python3
"""Exercise the CI aggregator with real bash and parsed workflow fixtures."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import unittest

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github/workflows/ci.yml"
GATES = ("validation", "quality", "security", "shell-checks", "spell-check")


class CiGatingTests(unittest.TestCase):
    def setUp(self):
        self.workflow = yaml.safe_load(WORKFLOW.read_text())
        self.job = self.workflow["jobs"]["ci-required"]

    def test_remaining_jobs_gate_merge(self):
        self.assertEqual(set(self.job["needs"]), set(GATES))
        step = self.job["steps"][0]
        expected = {name.upper().replace("-", "_") + "_RESULT":
                    "${{ needs." + name + ".result }}" for name in GATES}
        self.assertEqual(step["env"], expected)
        for result in ("success", "skipped", "failure", "cancelled", ""):
            for name in GATES:
                with self.subTest(result=result, job=name):
                    values = dict.fromkeys(expected, "success")
                    values[name.upper().replace("-", "_") + "_RESULT"] = result
                    run = subprocess.run(
                        ["bash", "-c", step["run"]], env=values,
                        stdin=subprocess.DEVNULL, capture_output=True, text=True,
                        timeout=5,
                    )
                    self.assertEqual(run.returncode, 0 if result in
                                     ("success", "skipped") else 1, run.stderr)
                    if run.returncode:
                        self.assertIn("FAIL " + name + ":", run.stderr)

    def test_validator(self):
        spec = importlib.util.spec_from_file_location(
            "ci_gating", ROOT / "scripts/check-ci-gating.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate(self.workflow)
        variants = []
        for name in GATES:
            changed = copy.deepcopy(self.workflow)
            changed["jobs"]["ci-required"]["needs"].remove(name)
            variants.append((changed, "needs"))
            changed = copy.deepcopy(self.workflow)
            del changed["jobs"][name]
            variants.append((changed, "missing gating job"))
            changed = copy.deepcopy(self.workflow)
            del changed["jobs"]["ci-required"]["steps"][0]["env"][
                name.upper().replace("-", "_") + "_RESULT"]
            variants.append((changed, "result mappings"))
        changed = copy.deepcopy(self.workflow)
        changed["jobs"]["ci-required"]["steps"][0]["env"]["QUALITY_RESULT"] = (
            "${{ needs.validation.result }}")
        variants.append((changed, "result mappings"))
        changed = copy.deepcopy(self.workflow)
        changed["jobs"]["ci-required"]["needs"].append("retired-job")
        variants.append((changed, "needs"))
        changed = copy.deepcopy(self.workflow)
        changed["jobs"]["ci-required"]["if"] = "success()"
        variants.append((changed, "always()"))
        variants.extend((value, "workflow") for value in (None, {}, "invalid"))
        for changed, cause in variants:
            with self.subTest(cause=cause):
                with self.assertRaisesRegex(ValueError, cause):
                    module.validate(changed)
        changed = copy.deepcopy(self.workflow)
        changed["jobs"]["ci-required"]["if"] = "${{ always() }}"
        module.validate(changed)
        # YAML wrapping, quoted keys and comment blocks preserve the contract.
        text = yaml.safe_dump(self.workflow, default_flow_style=False)
        module.validate(yaml.safe_load("# First comment\n# Second comment\n" + text))


if __name__ == "__main__":
    unittest.main()
