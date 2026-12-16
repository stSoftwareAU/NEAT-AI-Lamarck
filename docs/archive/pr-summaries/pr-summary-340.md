## Summary

Before: the `TypeScript Validity` job in `ci.yml` (the repo's only `denoland/setup-deno` step) asked for `deno-version: v2.x`, so CI installed whatever the newest Deno 2.x was on the day it ran.

After: CI installs exactly Deno 2.9.9, read from `.deno-version` at the repo root, the same file hosts will read. Moving to a new Deno is a one-line change to that file. This is phase 0 ("freeze") of the Deno migration.

How: added `.deno-version` (`2.9.9`), added a `!.deno-version` exception to `.gitignore` (it ignores `.*`, so the file would otherwise never be committed), and replaced `deno-version: v2.x` with `deno-version-file: .deno-version` in the setup-deno step. The action's SHA pin and its `# v2.0.5` comment are unchanged, and the job already checks the repo out before setup-deno. No version bump: CONTRIBUTING says CI-config-only changes need none, and `version-increment.yml` only runs on `lamarck/src/**`, `lamarck/Cargo.toml`, `Cargo.lock` and its own files. There is no issue for this change, so nothing is closed.

## Evidence

```mermaid
flowchart LR
    F[.deno-version 2.9.9] --> CI[setup-deno deno-version-file]
    F --> H[hosts]
    G[check-workflow-deno-pin.sh] -.guards.-> CI
    G -.guards.-> F
```

## Test Plan

The repo tests its workflows with `scripts/check-*.sh` gates and `scripts/test-check-*.sh` fixtures, so this follows that idiom (tests first):

- **Added** `scripts/check-workflow-deno-pin.sh`: fails unless every `denoland/setup-deno` step in `.github/workflows/` and `.github/actions/*/action.yml` sets `deno-version-file: .deno-version` and none sets `deno-version:`, and `.deno-version` holds exactly one `2.9.x` version and a newline.
- **Added** `scripts/test-check-workflow-deno-pin.sh`: runs the real gate on throwaway fixtures (pinned passes; `v2.x`, both inputs, another file, no input, missing file, `v2.x` / `2.8.1` / two versions in the file, and a composite action with `v2.x` all fail; unknown option exits 2) and on this repository.
- Both run in `ci.yml`'s Project Validation job next to the npm pin gate, and in `quality.sh`.

Before the change the fixture test passed 11/12 and failed "this repository passes" (the gate reported `ci.yml:282` and the missing `.deno-version`); after it, 12/12 pass. `shellcheck -x -s bash` is clean on both scripts and `quality.sh`; `scripts/typescript-check.sh` passes under Deno 2.9.9; the other `check-*` workflow gates still pass. No test was removed or changed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
