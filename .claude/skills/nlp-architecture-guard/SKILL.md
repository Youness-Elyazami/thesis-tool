---
name: nlp-architecture-guard
description: Enforce cross-platform Python (Linux/Windows/macOS) and 16GB RAM constraints whenever building or modifying FastAPI routes, spaCy/cefrpy/wordfreq pipelines, or local Ollama SLM calls.
---

# Architecture & Environment Rules
1. OS-Agnostic Python Only:
   - Use pathlib.Path for every file path; never hardcode forward slashes or backslashes.
   - Pass encoding="utf-8" explicitly on every open(), read_text(), and write_text() call.
   - Never use Linux-only shell commands (grep, sed, awk) or os.fork().
2. 16GB RAM & Offline Budget:
   - Load spaCy (en_core_web_sm), cefrpy, and wordfreq once as singleton FastAPI lifespan dependencies; never reload models per request.
   - Keep local Ollama SLM prompts compact with deterministic JSON output and temperature=0.2 for experimental reproducibility.
3. Deterministic i+1 Pipeline:
   - Keep lexical profiling (spaCy + cefrpy + wordfreq) strictly decoupled from SLM text rewriting so it can be unit-tested offline.
