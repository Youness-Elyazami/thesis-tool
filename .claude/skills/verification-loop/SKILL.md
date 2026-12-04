---
name: verification-loop
description: Run a four-phase verification of a Claude Code session's work — import check, pytest, security search, and diff review — then produce a PASS/FAIL verification report. Use when verifying work after completing a feature or refactor, before creating a PR, or when quality gates must pass.
license: MIT
metadata:
  origin: ECC
---

# Verification Loop Skill

A comprehensive verification system for Claude Code sessions.

## When to Use

Invoke this skill:
- After completing a feature or significant code change
- Before creating a PR
- When you want to ensure quality gates pass
- After refactoring

## Verification Phases

### Phase 1: Import Check
```bash
.venv/Scripts/python -c "import thesis_tool"
```

If the import fails, STOP and fix before continuing.

### Phase 2: Test Suite
```bash
.venv/Scripts/python -m pytest
```

Report total, passed, failed and skipped tests.

### Phase 3: Security Search
```bash
# Check for hardcoded secrets
git grep -nIiE "sk-[a-z0-9]{16,}|(api_key|secret|password|token)[[:space:]]*=[[:space:]]*['\"]" -- "*.py" "*.toml" "*.html"

# Check for stray debugging calls
git grep -nE "breakpoint\(|pdb\.set_trace" -- "*.py"
```

`git grep` covers tracked files only; read new untracked files during the diff review.

### Phase 4: Diff Review
```bash
git status --short
git diff HEAD --stat
git diff HEAD
```

Review each changed file for:
- Unintended changes
- Missing error handling
- Potential edge cases

## Target Acceptance

When the requested outcome requires deployment or target-environment verification,
report target acceptance separately from local checks. Record the environment and
installed version when known, the evidence, and the next permitted check or precise
access dependency. Passing local checks, review, merge, or release does not establish
target acceptance. Report VERIFIED or FAILED for an executed target check, with its evidence.
Do not access production or make external changes without authorization. For
local-only tasks, mark target acceptance as not applicable.

For example: local checks PASS; staging verification NOT PERFORMED (no access);
next step: an authorized maintainer runs the staging smoke test.

## Output Format

After running all phases, produce a verification report:

```
VERIFICATION REPORT
==================

Import:    [PASS/FAIL]
Tests:     [PASS/FAIL] (X passed, Y failed, Z skipped)
Security:  [PASS/FAIL] (X issues)
Diff:      [X files changed]

Overall:   [READY/NOT READY]
Target:    [VERIFIED/FAILED/NOT PERFORMED/NOT APPLICABLE] (environment/version, evidence)
Next permitted step: [check or access dependency; none if complete/not applicable]

Issues to Fix:
1. ...
2. ...
```

## When to Rerun

Rerun after completing a feature or refactor, and before freezing a build.
