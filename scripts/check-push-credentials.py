#!/usr/bin/env python3
"""Validate the credential this repository's bot jobs push with (Issue #383).

auto-format.yml, family-sync.yml and version-increment.yml commit to a pull
request's branch through NEAT-AI-core's `bot-push` action. It mints a GitHub
App token for this repository alone, which GitHub expires within the hour, and a
push made with it starts the branch's checks. Given the shared ACTIONS_PUSH
token, or left to fall back to GITHUB_TOKEN, the action would quietly push with
that instead when it has no App token.

Every workflow and local composite action:
  1. Reads no ACTIONS_PUSH, and passes on no secret it does not name
     (`secrets: inherit`, `toJSON(secrets)`, a computed `secrets[...]`).
Every bot-push step:
  2. Is given the push App's client id and private key, no `push-pat`, and
     `allow-github-token: "false"`, so a missing credential fails the job.
  3. Has no `if:`, and neither it nor its job sets `continue-on-error`, which
     would hide that failure.
  4. Sits in a workflow where no job is granted a write scope: the App's token
     does the push.
Each of the three workflows above:
  5. Runs on pull requests as they are opened, updated and reopened, and has a
     bot-push step.

Usage: check-push-credentials.py [GITHUB_DIR]

Exit codes: 0 rules satisfied, 1 a rule is broken, 2 no workflow is found.
"""
from pathlib import Path
import re
import sys

try:
    import yaml
except ImportError:
    sys.exit("FAIL: PyYAML is required (python3 -m pip install pyyaml)")

DEFAULT_DIR = Path(__file__).resolve().parent.parent / ".github"
WRITERS = ("auto-format.yml", "family-sync.yml", "version-increment.yml")
BOT_PUSH = re.compile(
    r"^stSoftwareAU/NEAT-AI-core/\.github/actions/bot-push@", re.IGNORECASE
)
APP_INPUTS = {
    "app-client-id": "ACTIONS_PUSH_APP_CLIENT_ID",
    "app-private-key": "ACTIONS_PUSH_APP_PRIVATE_KEY",
}
SHARED = re.compile(
    r"\bsecrets\s*(?:\.\s*ACTIONS_PUSH(?!\w)|\[\s*'ACTIONS_PUSH'\s*\])",
    re.IGNORECASE,
)
UNNAMED = re.compile(
    r"toJSON\s*\(\s*secrets\s*\)"
    r"|\bsecrets\s*\.\s*\*"
    r"|\bsecrets\s*\[(?!\s*'[^']*'\s*\])",
    re.IGNORECASE,
)
PULL_REQUEST_TYPES = ("opened", "synchronize", "reopened")


def strings(node):
    """Yield every string in parsed YAML, keys included."""
    stack, seen = [node], set()
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, (dict, list)) and id(node) not in seen:
            seen.add(id(node))
            if isinstance(node, dict):
                stack.extend(node.keys())
                stack.extend(node.values())
            else:
                stack.extend(node)


def secret_problems(where, node):
    """Rule 1, on every expression under `node`."""
    for text in strings(node):
        # Everything after the first `${{`: fail-closed, and linear.
        _, found, expression = text.partition("${{")
        if not found:
            continue
        if SHARED.search(expression):
            yield f"{where}: reads the shared ACTIONS_PUSH token"
        if UNNAMED.search(expression):
            yield f"{where}: passes on secrets it does not name"


def bot_push_steps(holder):
    """The bot-push steps of a job, or of a composite action's `runs`."""
    steps = holder.get("steps") if isinstance(holder, dict) else None
    return [
        step
        for step in (steps if isinstance(steps, list) else [])
        if isinstance(step, dict) and BOT_PUSH.match(str(step.get("uses")))
    ]


def step_problems(where, step):
    """Rules 2 and 3, on one bot-push step."""
    inputs = step.get("with")
    inputs = inputs if isinstance(inputs, dict) else {}
    # GitHub matches input names case-insensitively, so `Push-Pat` counts too.
    inputs = {str(name).lower(): value for name, value in inputs.items()}
    for name, secret in APP_INPUTS.items():
        value = inputs.get(name)
        if not re.fullmatch(rf"\$\{{\{{\s*secrets\.{secret}\s*\}}\}}", str(value).strip()):
            yield f"{where}: {name} must be ${{{{ secrets.{secret} }}}}, not {value!r}"
    if "push-pat" in inputs:
        yield f"{where}: push-pat gives bot-push another token to push with"
    allow = inputs.get("allow-github-token")
    if allow is not False and allow != "false":
        yield f'{where}: allow-github-token must be "false", not {allow!r}'
    if "if" in step:
        yield f"{where}: an if: on the bot-push step can skip the push"
    if step.get("continue-on-error", False) is not False:
        yield f"{where}: continue-on-error on the bot-push step hides its failure"


def permission_problems(workflow):
    """Rule 4, on every job of a workflow that pushes."""
    for name, job in workflow["jobs"].items():
        scopes = job.get("permissions", workflow.get("permissions"))
        if not isinstance(scopes, dict):
            yield f"job {name}: permissions must list its scopes, not {scopes!r}"
            continue
        written = [str(scope) for scope, level in scopes.items() if level == "write"]
        if written:
            yield f"job {name}: is granted write on {', '.join(written)}"


def trigger_problems(workflow):
    """Rule 5's triggers. PyYAML reads the key `on` as True."""
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        on = [on]
    if isinstance(on, list):
        on = dict.fromkeys(str(event) for event in on)
    if not isinstance(on, dict) or "pull_request" not in on:
        yield "must run on pull_request"
        return
    event = on["pull_request"] if on["pull_request"] is not None else {}
    types = event.get("types", PULL_REQUEST_TYPES) if isinstance(event, dict) else []
    types = [types] if isinstance(types, str) else types
    types = types if isinstance(types, (list, tuple)) else []
    for kind in PULL_REQUEST_TYPES:
        if kind not in types:
            yield f"pull_request types must include {kind}"


def workflow_problems(workflow, writer):
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict):
        yield "has no jobs mapping"
        return
    rest = {key: value for key, value in workflow.items() if key != "jobs"}
    yield from secret_problems("workflow", rest)
    pushes = False
    for name, job in jobs.items():
        if not isinstance(job, dict):
            yield f"job {name}: must be a mapping"
            continue
        yield from secret_problems(f"job {name}", job)
        if job.get("secrets") == "inherit":
            yield f"job {name}: `secrets: inherit` passes on secrets it does not name"
        for step in bot_push_steps(job):
            pushes = True
            yield from step_problems(f"job {name}", step)
            if job.get("continue-on-error", False) is not False:
                yield f"job {name}: continue-on-error on the job hides a failed push"
    if pushes and all(isinstance(job, dict) for job in jobs.values()):
        yield from permission_problems(workflow)
    if writer:
        yield from trigger_problems(workflow)
        if not pushes:
            yield "has no bot-push step"


def action_problems(action):
    yield from secret_problems("action", action)
    for step in bot_push_steps(action.get("runs")):
        yield from step_problems("composite action", step)


def file_problems(path, is_workflow):
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as error:  # PyYAML raises more than YAMLError.
        yield f"not valid YAML or UTF-8: {error}"
        return
    if not isinstance(document, dict):
        yield "the file must be a mapping"
    elif is_workflow:
        yield from workflow_problems(document, path.name in WRITERS)
    else:
        yield from action_problems(document)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    workflows = sorted(
        path for pattern in ("*.yml", "*.yaml") for path in root.glob(f"workflows/{pattern}")
    )
    if not workflows:
        print(f"FAIL: no workflow found in {root / 'workflows'}", file=sys.stderr)
        return 2
    actions = sorted(
        path
        for pattern in ("action.yml", "action.yaml")
        for path in root.glob(f"actions/**/{pattern}")
    )
    broken = [
        (path, problem)
        for paths, is_workflow in ((workflows, True), (actions, False))
        for path in paths
        for problem in file_problems(path, is_workflow)
    ]
    names = {path.name for path in workflows}
    broken += [
        (root / "workflows" / name, "this bot-push workflow is missing")
        for name in WRITERS
        if name not in names
    ]
    for path, problem in broken:
        print(f"FAIL {path}: {problem}", file=sys.stderr)
    if broken:
        return 1
    print(f"OK   {root}: bot pushes use only the push App's token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
