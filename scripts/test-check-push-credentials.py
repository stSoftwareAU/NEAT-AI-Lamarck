#!/usr/bin/env python3
"""Tests for scripts/check-push-credentials.py.

Each case changes one thing in a copy of the repository's own workflows and
composite actions, runs the real checker on it and asserts which rule it names.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripts/check-push-credentials.py"
WRITERS = ("auto-format.yml", "family-sync.yml", "version-increment.yml")
ACTION = "actions/rust-toolchain/action.yml"
SHARED = "reads the shared ACTIONS_PUSH token"
UNNAMED = "passes on secrets it does not name"


class PushCredentialTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.github = Path(work.name)
        for part in ("workflows", "actions"):
            shutil.copytree(ROOT / ".github" / part, self.github / part)

    def load(self, name):
        path = self.github / "workflows" / name
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def dump(self, name, document):
        path = self.github / "workflows" / name
        path.write_text(yaml.safe_dump(document), encoding="utf-8")

    @staticmethod
    def push(workflow):
        """The job holding the bot-push step, and the step."""
        return next(
            (job, step)
            for job in workflow["jobs"].values()
            for step in job["steps"]
            if "/bot-push@" in step.get("uses", "")
        )

    def change(self, name, mutate):
        """Reset the copy's `name`, then apply `mutate(workflow, job, step)`."""
        shutil.copy(ROOT / ".github/workflows" / name, self.github / "workflows" / name)
        workflow = self.load(name)
        mutate(workflow, *self.push(workflow))
        self.dump(name, workflow)

    def run_checker(self):
        return subprocess.run(
            [sys.executable, str(CHECKER), str(self.github)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def assert_rejected(self, *needles):
        """Every needle is reported, and nothing else is."""
        result = self.run_checker()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        for needle in needles:
            self.assertIn(needle, result.stderr)
        for line in result.stderr.splitlines():
            if line.startswith("FAIL "):
                self.assertTrue(any(needle in line for needle in needles), line)

    def assert_accepted(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def set_env(self, value):
        workflow = self.load("ci.yml")
        workflow["jobs"]["quality"]["env"]["TOKEN"] = value
        self.dump("ci.yml", workflow)

    def test_accepts_the_committed_workflows(self):
        self.assert_accepted()

    def test_rejects_a_writer_given_the_shared_token_back(self):
        for name in WRITERS:
            with self.subTest(name=name):
                self.setUp()
                self.change(name, lambda w, j, s: s["with"].update(
                    {"push-pat": "${{ secrets.ACTIONS_PUSH }}"}))
                self.assert_rejected("job commit: push-pat", f"job commit: {SHARED}")

    def test_rejects_any_push_pat(self):
        for name in ("push-pat", "Push-Pat"):
            with self.subTest(name=name):
                self.change("family-sync.yml", lambda w, j, s: s["with"].update(
                    {name: "${{ github.token }}"}))
                self.assert_rejected("job commit: push-pat")

    def test_rejects_every_spelling_of_the_shared_token(self):
        for value in (
            "${{secrets.actions_push}}",
            "${{ secrets['ACTIONS_PUSH'] }}",
            "${{ steps.app.outputs.token || secrets.ACTIONS_PUSH }}",
            "${{ github.token ||\n  secrets[\n  'ACTIONS_PUSH'\n  ] }}",
        ):
            with self.subTest(value=value):
                self.set_env(value)
                self.assert_rejected(f"job quality: {SHARED}")

    def test_rejects_the_shared_token_in_a_script(self):
        workflow = self.load("ci.yml")
        workflow["jobs"]["quality"]["steps"].append(
            {"run": "echo '${{ secrets.ACTIONS_PUSH }}'"})
        self.dump("ci.yml", workflow)
        self.assert_rejected(f"job quality: {SHARED}")

    def test_rejects_the_shared_token_in_a_composite_action(self):
        path = self.github / ACTION
        action = yaml.safe_load(path.read_text(encoding="utf-8"))
        action["runs"]["steps"][0]["env"] = {"TOKEN": "${{ secrets.ACTIONS_PUSH }}"}
        path.write_text(yaml.safe_dump(action), encoding="utf-8")
        self.assert_rejected(f"action.yml: action: {SHARED}")

    def test_rejects_secrets_it_does_not_name(self):
        for value in (
            "${{ toJSON(secrets) }}",
            "${{ secrets[format('ACTIONS_{0}', 'PUSH')] }}",
        ):
            with self.subTest(value=value):
                self.set_env(value)
                self.assert_rejected(f"job quality: {UNNAMED}")

    def test_rejects_inherited_secrets(self):
        workflow = self.load("ci.yml")
        workflow["jobs"]["called"] = {"uses": "./x.yml", "secrets": "inherit"}
        self.dump("ci.yml", workflow)
        self.assert_rejected("job called: `secrets: inherit`")

    def test_accepts_look_alikes(self):
        for value in (
            "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
            "${{ secrets['CODECOV_TOKEN'] }}",
            "ACTIONS_PUSH",
        ):
            with self.subTest(value=value):
                self.set_env(value)
                self.assert_accepted()

    def test_accepts_a_comment_naming_the_shared_token(self):
        with (self.github / "workflows/ci.yml").open("a", encoding="utf-8") as file:
            file.write("# ${{ secrets.ACTIONS_PUSH }}\n")
        self.assert_accepted()

    def test_rejects_allowing_the_github_token(self):
        for value in (None, "true", True):
            with self.subTest(value=value):
                def mutate(w, j, s):
                    del s["with"]["allow-github-token"]
                    if value is not None:
                        s["with"]["allow-github-token"] = value

                self.change("auto-format.yml", mutate)
                self.assert_rejected("job commit: allow-github-token")

    def test_accepts_a_yaml_false(self):
        self.change("auto-format.yml", lambda w, j, s: s["with"].update(
            {"allow-github-token": False}))
        self.assert_accepted()

    def test_rejects_a_wrong_app_input(self):
        swapped = {
            "app-client-id": "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}",
            "app-private-key": "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
        }
        for key, other in swapped.items():
            for value in (None, "", other):
                with self.subTest(key=key, value=value):
                    def mutate(w, j, s):
                        del s["with"][key]
                        if value is not None:
                            s["with"][key] = value

                    self.change("version-increment.yml", mutate)
                    self.assert_rejected(f"job commit: {key} must be")

    def test_rejects_a_hidden_or_skipped_push(self):
        cases = {
            "an if:": lambda w, j, s: s.update({"if": "always()"}),
            "on the bot-push step": lambda w, j, s: s.update({"continue-on-error": True}),
            "on the job": lambda w, j, s: j.update({"continue-on-error": True}),
        }
        for needle, mutate in cases.items():
            with self.subTest(needle=needle):
                self.change("family-sync.yml", mutate)
                self.assert_rejected(needle)

    def test_accepts_continue_on_error_false(self):
        def mutate(w, j, s):
            j["continue-on-error"] = s["continue-on-error"] = False

        self.change("family-sync.yml", mutate)
        self.assert_accepted()

    def test_rejects_a_write_scope(self):
        def write_all(w, j, s):
            del j["permissions"]
            w["permissions"] = "write-all"

        def nowhere(w, j, s):
            del w["permissions"]
            for job in w["jobs"].values():
                job.pop("permissions", None)

        cases = {
            "job commit: is granted write on contents": lambda w, j, s: j.update(
                {"permissions": {"contents": "write"}}),
            "job auto-format: is granted write on issues": lambda w, j, s: w["jobs"][
                "auto-format"].update({"permissions": {"issues": "write"}}),
            "permissions must list its scopes, not 'write-all'": write_all,
            "permissions must list its scopes, not None": nowhere,
        }
        for needle, mutate in cases.items():
            with self.subTest(needle=needle):
                self.change("auto-format.yml", mutate)
                self.assert_rejected(needle)

    def test_rejects_a_writer_that_misses_pull_request_updates(self):
        cases = {
            "types must include synchronize": lambda w, j, s: w[True][
                "pull_request"].update({"types": ["opened", "reopened"]}),
            "must run on pull_request": lambda w, j, s: w.update(
                {True: "workflow_dispatch"}),
        }
        for needle, mutate in cases.items():
            with self.subTest(needle=needle):
                self.change("auto-format.yml", mutate)
                self.assert_rejected(needle)

    def test_accepts_other_triggers_and_default_types(self):
        cases = {
            "dispatch": lambda w, j, s: w[True].update({"workflow_dispatch": None}),
            "default types": lambda w, j, s: w[True]["pull_request"].pop("types"),
        }
        for label, mutate in cases.items():
            with self.subTest(label=label):
                self.change("auto-format.yml", mutate)
                self.assert_accepted()

    def test_rejects_a_writer_with_no_bot_push_step(self):
        self.change("family-sync.yml", lambda w, j, s: j["steps"].remove(s))
        self.assert_rejected("has no bot-push step")

    def test_rejects_a_deleted_writer(self):
        (self.github / "workflows/version-increment.yml").unlink()
        self.assert_rejected("version-increment.yml: this bot-push workflow is missing")

    def test_rejects_an_unreadable_workflow(self):
        cases = {
            b"jobs: [\n": "not valid YAML",
            b"\xff\n": "not valid YAML or UTF-8",
            b"- jobs\n": "the file must be a mapping",
            b"name: x\n": "has no jobs mapping",
            b"jobs:\n  a: b\n": "job a: must be a mapping",
        }
        for content, needle in cases.items():
            with self.subTest(content=content):
                (self.github / "workflows/ci.yml").write_bytes(content)
                self.assert_rejected(f"ci.yml: {needle}")

    def test_reports_no_workflows_with_exit_2(self):
        shutil.rmtree(self.github / "workflows")
        result = self.run_checker()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("no workflow found", result.stderr)


if __name__ == "__main__":
    unittest.main()
