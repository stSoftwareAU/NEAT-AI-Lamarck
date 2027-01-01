#!/usr/bin/env python3
"""Refuse a reference to a repository that is not public (issue #363).

A public repository has to build and run without a private one. Only public
names are listed here: a name that is not on the list is reported by file and
line, never spelled out, so neither this file nor its output names a private
repository.

Two forms are read: a GitHub reference (owner/name), and a path to a sibling
clone (../<name>/, which starts with a capital in this family). CHANGELOG.md,
docs/archive and docs/evidence are records of past work and are left alone.

  check-private-repo-refs.py [ROOT]
"""
from pathlib import Path
import re
import subprocess
import sys

OWNER = "stSoftwareAU"
PUBLIC = {name.lower() for name in (
    "NEAT-AI", "NEAT-AI-Backpropagation", "NEAT-AI-core", "NEAT-AI-Discovery",
    "NEAT-AI-Examples", "NEAT-AI-Explore", "NEAT-AI-Forests", "NEAT-AI-Lamarck",
    "NEAT-AI-Ockham", "NEAT-AI-Predict", "NEAT-AI-Rebase", "NEAT-AI-Refinery",
    "NEAT-AI-scorer", "NEAT-AI-Snapshot", "VibeCoder",
)}
RECORDS = ("CHANGELOG.md", "docs/archive/", "docs/evidence/")
# `@owner/team` in CODEOWNERS is a team, not a repository.
GITHUB = re.compile(rf"(?<![@\w-]){OWNER}/([\w.-]+)", re.IGNORECASE)
SIBLING = re.compile(r"\.\./([A-Z][\w.-]*)/")


def is_public(name):
    name = name.rstrip(".").removesuffix(".git").lower()
    # `NEAT-AI-` alone is the start of a pattern or a placeholder.
    return name in PUBLIC or name == "neat-ai-"


def findings(root):
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                            check=True, capture_output=True).stdout.decode()
    paths = [p for p in listed.split("\0") if p and not p.startswith(RECORDS)]
    if not paths:
        raise ValueError(f"no tracked files to check under {root}")
    for path in paths:
        file = root / path
        if not file.is_file():
            continue
        text = file.read_bytes().decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            names = GITHUB.findall(line) + SIBLING.findall(line)
            if not all(is_public(name) for name in names):
                yield f"{path}:{number}"


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    try:
        found = list(findings(root))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FAIL private repository references: {error}", file=sys.stderr)
        return 1
    if found:
        print("FAIL these lines refer to a repository that is not on the public list:",
              file=sys.stderr)
        for place in found:
            print(f"  {place}", file=sys.stderr)
        print("Describe it without its name. If it is public, add it to PUBLIC in "
              "scripts/check-private-repo-refs.py.", file=sys.stderr)
        return 1
    print("Private repository references: none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
