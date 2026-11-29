---
name: lean-code-optimizer
description: Audit and optimize Python modules in src/thesis_tool/ for minimal line count, zero dead code, fast spaCy/SQLite execution, and low memory overhead.
---

# Zero-Bloat & Runtime Optimization Rules

1. **Eliminate Dead & Redundant Code:** Delete unused imports, unreferenced functions, unreachable branches, and trivial one-line wrappers; flatten nested conditionals with early returns.
2. **NLP & Data Hot-Path Efficiency:** Traverse each `spacy.tokens.Doc` in a single pass, pre-compile `re.compile()` patterns at module level, and use `set` lookups.
3. **Strict Verification:** Never alter experimental condition logic or public schemas; run `uv run pytest` after every optimization pass.
