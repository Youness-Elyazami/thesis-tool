---
name: methodology-chronicler
description: Automatically document the SLA, cognitive load, or experimental validity rationale in docs/methodology_rationale.md whenever building or modifying features, prompts, UI controls, or logging schemas.
---

# Methodology Rationale Documentation Rule

Whenever you implement or modify a module, prompt rule, UI control, or database schema in `src/thesis_tool/`:
1. After `uv run pytest` passes, append a concise, formal academic paragraph (3-5 sentences) to the relevant section of `docs/methodology_rationale.md`.
2. Explain **what** mechanism was implemented and **why** it was included to protect experimental validity, control cognitive load/time-on-task, operationalize Krashen i+1 input, or ensure measurement reproducibility.
3. Keep the prose crisp and ready to adapt directly into an Applied Linguistics MA thesis Methodology chapter.
