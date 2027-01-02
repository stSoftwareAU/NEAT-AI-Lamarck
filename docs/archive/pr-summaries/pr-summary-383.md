## Summary

Auto Format, Family Sync and Version Increment now push only with the
short-lived GitHub App token that NEAT-AI-core's `bot-push` action mints. They
no longer pass it the shared `ACTIONS_PUSH` token or let it fall back to
`GITHUB_TOKEN`, and their `commit` jobs drop from `contents: write` to
`contents: read`. A new check, `scripts/check-push-credentials.py`, holds every
workflow to this in CI and in `quality.sh`.

Closes #383

**Owner step: set up the push App, ideally before merging.** This repository
can see neither `ACTIONS_PUSH_APP_CLIENT_ID` nor `ACTIONS_PUSH_APP_PRIVATE_KEY`,
in its own secrets or the organisation's. Until an administrator adds them, a
bot job that has a change to push fails, and formatting fixes, `neat-core` pin
moves and version bumps stay off the branch. Those jobs are not required checks,
so pull requests can still merge. The steps are in README → "Bot push
credential".

## Spec

### Intent and Rationale

- A bot commit must start the pull request's checks. A push with `GITHUB_TOKEN`
  does not, so these three jobs need an App token rather than the native one.
- `bot-push` already mints a token for one repository with `contents: write`
  only, on every push. The callers only had to stop offering it other
  credentials, so no shared logic is copied here.

### Essential Design Decisions

- No credential means a red job: `allow-github-token` is `"false"`, there is no
  `push-pat`, and the check refuses a step `if:` or a `continue-on-error` that
  could hide the failure.
- The credential and write-scope rules have one owner, a Python check that
  parses the YAML, adopted from NEAT-AI-Backpropagation#297. The shell checks
  lose their old rules, which required `ACTIONS_PUSH` and `contents: write`.
- The `bot-push` pin moves from v0.50.0 to v0.51.10, the sibling's version. It
  gives git the token over a pipe instead of in git's arguments.
- This branch carries the sync Family Sync would otherwise push (`runlib.sh`,
  `family-pins.sh`, the `neat-core` and `neat-cli` pins from v0.51.1 to
  v0.51.10, and a version bump), because its own run has no App to push with.
  The three canonical scripts are byte-identical to NEAT-AI-core's `Develop`
  copies. The `family-pins.sh` refresh adds support for pins on the `NEAT-AI`
  repository, which nothing here declares.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@75e0bb855fc7 — since
  2027-01-01T07:26:32Z (issue opened) — 1 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #382 touches
  `auto-format.yml` but leaves the shared token in place; its package step is
  kept.
- The organisation secrets this repository can see are `ACTIONS_PUSH`,
  `CODECOV_TOKEN` and `GITLEAKS_LICENSE`; it has none of its own. Only names
  were listed.
- stSoftwareAU/VibeCoder#6566, the managed credential contract, is still open.
  This follows its text and the closed stSoftwareAU/VibeCoder#6567 policy, and
  uses no code from either.

## Evidence

CI configuration, scripts and documentation only; there is no visual surface.

```mermaid
flowchart LR
    A["Job with scripts<br/>contents: read, no App secret"] -- patch --> B["commit job<br/>contents: read"]
    B --> C{"bot-push mints<br/>an App token"}
    C -- "minted: this repository,<br/>contents: write" --> D["Push starts<br/>the PR's checks"]
    C -- "refused or not set up" --> E["Job fails,<br/>nothing pushed"]
    C -- "Dependabot run,<br/>secrets withheld" --> F["Warning, change left out,<br/>job passes"]
```

- The new check reports 12 problems on the base branch's workflows, four in each
  of the three files: the shared token, `push-pat`, the missing
  `allow-github-token` and the write scope. It reports none at the head, and
  none in the repository's other workflows on either side.
- NEAT-AI-core's own tests of the action, run at the pinned commit `abb24d37`:
  all 18 pass. They cover a successful push, a failure when there is no
  credential, and the token staying out of arguments, output and git files.
- `actionlint` reports nothing on the four changed workflows.
- `./quality.sh` passed on the head's code, including the build and tests
  against `neat-core` v0.51.10.
- Family Sync's steps, replayed on the head: all three canonical scripts match,
  `shellcheck` and both script test suites pass, and `family-pins.sh` moves no
  pin. There is nothing for its `commit` job to push.
- Semgrep 1.175.0, the version CI pins, run as `semgrep ci` with `p/default`:
  0 findings. Semgrep 1.190.0 reports one, on the `local IFS='.'` line of
  `family-pins.sh`. `Develop`'s copy has the same line, and the file must stay
  byte-identical to NEAT-AI-core's, so it is not edited here.

Not checked: a live App push, because the App is not set up yet.

## Test Plan

- Added `scripts/test-check-push-credentials.py`: 22 tests, all passing. Each
  changes a copy of the committed workflows and asserts the rule reported. They
  cover:
  - the shared token in several spellings, in a script and in a composite action;
  - unnamed or inherited secrets;
  - missing or swapped App inputs, and the `GITHUB_TOKEN` fallback;
  - hidden failures, write scopes, lost pull request triggers, a missing writer
    and unreadable files;
  - look-alikes that must pass.
- `scripts/test-check-bot-push-callers.sh`: three cases removed.
  - "caller drops push-pat → fail" is obsolete: the issue requires the opposite
    ("no longer depend on shared-credential paths").
    `test_rejects_a_writer_given_the_shared_token_back` and
    `test_rejects_any_push_pat` now protect the credential.
  - "caller drops the App client id → fail" and "caller drops the App private
    key → fail" moved to `test_rejects_a_wrong_app_input`, which covers a
    missing, empty and swapped value of each.
- `scripts/test-check-family-sync-workflow.sh`: "no contents: write → fail" is
  removed, because the job no longer needs write access ("minimum job rights").
  `test_rejects_a_write_scope` covers the new rule. The write-all fixture is
  rebuilt from `contents: read`; its expected result is unchanged.
- `scripts/test-check-auto-format-workflow.sh` and
  `scripts/test-check-version-increment-workflow.sh`: each gains a
  "permissions: write-all → fail" case. No case is removed.
- No Rust test changed. `lamarck/tests/readme_contract.rs` and
  `lamarck/tests/contributing_contract.rs` pass against the new README section.
