"""Web UI: diagnose a text, adapt it, and log reading behaviour."""

import hashlib
import json
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import ollama
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

from thesis_tool.adapter import (
    CONDITIONS,
    MODEL,
    MODELS,
    AdaptationResult,
    Adapter,
    AdapterError,
    ChatClient,
    OllamaUnavailable,
    parse_keywords,
)
from thesis_tool.profiler import GRANULAR_LEVELS, LexicalProfiler, get_profiler
from thesis_tool.storage import StudyStore

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PACKAGE_DIR.parents[1] / "data" / "study_records.db"
# Per model call (one block), not per text; generous for CPU-only machines.
OLLAMA_TIMEOUT_S = 600.0
# No free text, so names and e-mail addresses are not typed into the study log.
PARTICIPANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _adaptation_record(result: AdaptationResult, participant_id: str) -> dict:
    present = [k for k in result.keywords if k.in_source]
    return {
        "event_type": "adaptation",
        "participant_id": participant_id,
        "condition_group": result.condition,
        "session_timestamp_utc": _now(),
        "source_text_id": hashlib.sha256(result.source_text.encode("utf-8")).hexdigest()[
            :16
        ],
        "adapted_text": result.adapted_text,
        "target_vocabulary_lemmas": json.dumps(
            [k.lemma for k in present], ensure_ascii=False
        ),
        "slm_model_name": result.model,
        "generation_latency_ms": result.latency_ms,
        "glossed_keywords": json.dumps(
            [k.lemma for k in present if k.glossed], ensure_ascii=False
        ),
        "missing_keywords": json.dumps(result.missing_keywords, ensure_ascii=False),
        **result.model_dump(
            include={
                "source_text", "source_level", "selected_level", "i_plus_1",
                "target_level", "adapted_level", "original_word_count",
                "adapted_word_count", "word_diff_pct", "within_parity", "attempts",
            }
        ),
    }


def create_app(
    profiler: LexicalProfiler | None = None,
    client: ChatClient | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.adapter = Adapter(
            profiler or get_profiler(),
            client or ollama.Client(timeout=OLLAMA_TIMEOUT_S),
        )
        app.state.store = StudyStore(db_path or DEFAULT_DB_PATH)
        yield

    app = FastAPI(title="Thesis text adapter", lifespan=lifespan)

    def error_page(request: Request, message: str, status: int, text: str):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"error": message, "text": text},
            status_code=status,
        )

    # Plain `def` routes run in a thread pool, so slow model calls do not block.

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {"text": ""})

    @app.post("/analyze", response_class=HTMLResponse)
    def analyze(request: Request, text: Annotated[str, Form()] = ""):
        try:
            analysis = request.app.state.adapter.analyze(text)
        except ValueError as error:
            return error_page(request, str(error), 422, text)
        return templates.TemplateResponse(
            request,
            "analysis.html",
            {
                "analysis": analysis,
                "levels": GRANULAR_LEVELS,
                "conditions": CONDITIONS,
                "models": MODELS,
            },
        )

    @app.post("/adapt", response_class=HTMLResponse)
    def adapt(
        request: Request,
        source_text: Annotated[str, Form()] = "",
        target_level: Annotated[str, Form()] = "",
        i_plus_1: Annotated[bool, Form()] = False,
        protected_keywords: Annotated[str, Form()] = "",
        participant_id: Annotated[str, Form()] = "",
        condition_group: Annotated[str, Form()] = "",
        model: Annotated[str, Form()] = MODEL,
    ):
        participant_id = participant_id.strip()
        try:
            if not PARTICIPANT_ID.fullmatch(participant_id):
                raise ValueError(
                    "Participant ID must be 1-64 letters, digits, '-' or '_', "
                    "starting with a letter or digit."
                )
            result = request.app.state.adapter.adapt(
                source_text,
                target_level or None,
                i_plus_1,
                parse_keywords(protected_keywords),
                condition_group,
                model,
            )
        except ValueError as error:
            return error_page(request, str(error), 422, source_text)
        except AdapterError as error:
            status = 503 if isinstance(error, OllamaUnavailable) else 502
            return error_page(request, str(error), status, source_text)
        event_id = request.app.state.store.append(
            _adaptation_record(result, participant_id)
        )
        return templates.TemplateResponse(
            request,
            "result.html",
            {"result": result, "participant_id": participant_id, "event_id": event_id},
        )

    @app.post("/reading")
    def reading(
        request: Request,
        event_id: Annotated[int, Form()],
        reading_duration_ms: Annotated[int, Form(ge=0, le=86_400_000)],
        interaction_count: Annotated[int, Form(ge=0, le=1_000_000)],
    ):
        store: StudyStore = request.app.state.store
        source = store.get(event_id)
        if source is None or source["event_type"] != "adaptation":
            raise HTTPException(404, "No adaptation with this event_id.")
        del source["id"]
        new_id = store.append(
            source
            | {
                "event_type": "reading",
                "ref_event_id": event_id,
                "session_timestamp_utc": _now(),
                "reading_duration_ms": reading_duration_ms,
                "interaction_count": interaction_count,
            }
        )
        return {"logged": True, "id": new_id}

    @app.get("/admin/export.csv")
    def export_csv(request: Request):
        return Response(
            request.app.state.store.export_csv(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="study_records.csv"'
            },
        )

    return app


app = create_app()
