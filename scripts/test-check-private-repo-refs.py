#!/usr/bin/env python3
"""WHAT: check-private-repo-refs.py refuses a private repository's name (issue #363)."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CHECK = Path(__file__).resolve().parent / "check-private-repo-refs.py"
OWNER = "stSoftwareAU"
# Made up, and joined at run time so that the real check passes over this file.
PRIVATE = "Made-Up-Private"


class PrivateRepoRefs(unittest.TestCase):
    def run_check(self, files):
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(["git", "init", "-q", root], check=True)
            for name, text in files.items():
                path = Path(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            subprocess.run(["git", "-C", root, "add", "-A"], check=True)
            return subprocess.run([sys.executable, str(CHECK), root],
                                  capture_output=True, text=True)

    def refused(self, text, name="scripts/run.sh"):
        result = self.run_check({name: "first line\n" + text + "\n"})
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(f"{name}:2", result.stderr)
        self.assertNotIn(PRIVATE.lower(), (result.stdout + result.stderr).lower())

    def accepted(self, text, name="scripts/run.sh"):
        result = self.run_check({name: text + "\n"})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_private_repository_is_refused_without_naming_it(self):
        self.refused(f"see https://github.com/{OWNER}/{PRIVATE}/issues/1")
        self.refused(f"see {OWNER}/{PRIVATE}#1", name="docs/guide.md")
        self.refused(f"see {OWNER.lower()}/{PRIVATE.lower()}")

    def test_a_default_that_points_at_a_private_clone_is_refused(self):
        self.refused(f'CREATURE="${{CREATURE:-../{PRIVATE}/network.json}}"')

    def test_a_private_name_beside_a_public_one_is_refused(self):
        self.refused(f"{OWNER}/NEAT-AI-core and {OWNER}/{PRIVATE}")

    def test_public_repositories_are_accepted(self):
        self.accepted(f"https://github.com/{OWNER}/NEAT-AI-core.git, {OWNER}/neat-ai.")
        self.accepted('SCORER="../NEAT-AI-scorer/target/release/rust_scorer"')

    def test_teams_patterns_and_paths_inside_the_repository_are_accepted(self):
        self.accepted(f"* @{OWNER}/developers", name=".github/CODEOWNERS")
        self.accepted(f"^https://github[.]com/{OWNER}/NEAT-AI-[A-Za-z]+$")
        self.accepted("[readme](../README.md) and ../src/lib.rs", name="docs/guide.md")

    def test_records_of_past_work_are_left_alone(self):
        for name in ("CHANGELOG.md", "docs/archive/pr.md", "docs/evidence/run.log"):
            result = self.run_check({name: f"{OWNER}/{PRIVATE}\n", "README.md": "hello\n"})
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_tree_with_nothing_to_check_fails(self):
        self.assertEqual(self.run_check({}).returncode, 1)


if __name__ == "__main__":
    unittest.main()
