---
name: research-data-logger
description: Implement or modify participant session logging, experimental condition routing, and CSV/SQLite export for the three-group vocabulary acquisition study.
---

# Research Data Collection Standards
1. Dual-Write Storage (SQLite + Flat CSV):
   - Store all participant interactions in data/study_records.db (SQLite WAL mode) AND expose a clean UTF-8 CSV export endpoint (/admin/export.csv).
2. Mandatory Logged Fields per Interaction:
   - participant_id, condition_group (control, experimental_without_i_plus_1, experimental_i_plus_1), session_timestamp_utc, source_text_id, adapted_text, target_vocabulary_lemmas (JSON), reading_duration_ms, interaction_count, slm_model_name, generation_latency_ms.
3. Data Integrity:
   - Never overwrite existing participant rows; append every event and flush immediately to disk.
