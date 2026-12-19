"""STAT web UI: diagnose a text, adapt it, revisit it and log reading behaviour."""

import hashlib
import io
import json
import re
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import TypeAdapter, ValidationError

from thesis_tool import exporter, ollama_models, pspp
from thesis_tool.descriptive import MEASURES, prefixed
from thesis_tool.fit import target_fit
from thesis_tool.adapter import (
    CONDITIONS,
    CONTROL,
    EXPERIMENTAL,
    EXPERIMENTAL_I_PLUS_1,
    MAX_COMMA_GLOSSES,
    DEFAULT_DISCIPLINE,
    MODEL,
    MODEL_NAME,
    MODELS,
    PARITY_PCT,
    AdaptationResult,
    Adapter,
    AdapterError,
    ChatClient,
    ItemTreatment,
    OllamaChat,
    OllamaUnavailable,
    OpenAIChat,
    TimeLimitReached,
    parse_keywords,
    parse_titles,
    parse_treatments,
    within_parity,
)
from thesis_tool.pairs import MIN_PAIR_GAP, check_record
from thesis_tool.profiler import (
    GRANULAR_LEVELS,
    MEASUREMENT_VERSION,
    LexicalProfiler,
    get_profiler,
)
from thesis_tool.storage import StudyStore, lf_text, text_file_id
from thesis_tool.text_repairs import TextRepair

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PACKAGE_DIR.parents[1] / "data" / "study_records.db"
# Per model call (one block), not per text; generous for CPU-only machines.
OLLAMA_TIMEOUT_S = 600.0
# No free text, so names and e-mail addresses are not typed into the study log.
PARTICIPANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MAX_DISCIPLINE_CHARS = 80  # as the Discipline field on the analysis page
# Study records and shutdown stay on this computer, also in --lan sessions.
LOCAL_CLIENTS = {"127.0.0.1", "::1"}
CSV_TYPE = "text/csv; charset=utf-8"


# Screen wording only: forms, database and CSV keep the values in CONDITIONS.
CONDITION_TEXT = {
    CONTROL: (
        "No change (control)",
        "The participant reads the source text as approved in Step 1: no model call, level "
        "or i+1 setting, and no comma glosses. Keywords are recorded as target words "
        "only.",
    ),
    EXPERIMENTAL: (
        "Experimental without i+1",
        "The model rewrites the text to the target level and keeps the protected "
        "keywords. i+1 is off. Nothing is explained unless you pick a comma gloss "
        "that passes the necessity gate.",
    ),
    EXPERIMENTAL_I_PLUS_1: (
        "Experimental i+1",
        "As the other experimental condition, but the target is always aimed one "
        "half-step above the chosen level (i+1).",
    ),
    # Rows logged before the three-group design keep their label in History.
    "untargeted_adaptation": ("General Level Rewrite (No Glosses), earlier version", ""),
    "i_plus_1_targeted": ("Targeted i+1 + Keyword Definitions, earlier version", ""),
}


# Per model: its note in the hidden list, and the line on its card.
MODEL_TEXT = {
    "qwen3.5:4b": ("default", "Default model"),
    "qwen3.5:9b": ("high-capacity GPU", "Higher capacity, needs a GPU"),
    "qwen2.5:3b": ("fast CPU", "Smaller and faster without a GPU"),
}

# The decorative title-bar keys: a popup title and quips, `rare` shown 1 time in 50.
WINDOW_QUIPS = {
    "min": {
        "title": "Minimize",
        "quips": [
            "The taskbar can wait. These thesis texts cannot.",
            "Hide? With unadapted paragraphs still on the desk?",
            "Minimizing is for tools with nothing left to adapt.",
            "I tried ducking. A B2 word saw me.",
            "No naps in the taskbar before data collection.",
            "Small window, same deadline.",
            "I'm staying up here where the CEFR levels are.",
            "Out of sight is not out of the methodology chapter.",
            "The taskbar is full of excuses. I'm not joining.",
        ],
        "rare": "You found the secret taskbar lounge. Your thesis has the only key.",
    },
    "max": {
        "title": "Maximize",
        "quips": [
            "Already at maximum academic power.",
            "Any bigger and I'd need ethics approval.",
            "This window has reached C2 size.",
            "Nowhere left to expand. I checked the corners.",
            "Maximum width, maximum rigour.",
            "I'm as big as your literature review.",
            "Further growth is left to future research.",
            "The monitor filed a complaint last time.",
            "100% of the window, 100% of the effort.",
        ],
        "rare": "Maximum exceeded. A committee has been formed to study your ambition.",
    },
    "close": {
        "title": "Close",
        "quips": [
            "Nice try, use Quit STAT.",
            "Error 403: Thesis not finished.",
            "Close? We were just getting to the results.",
            "This × is purely theoretical.",
            "Request rejected by Reviewer 2.",
            "I refuse, with 95% confidence.",
            "Not until every keyword has survived.",
            "You can't close what isn't peer reviewed.",
            "Access denied: your supervisor is watching.",
        ],
        "rare": "Fine, I'm closing… just kidding. Go write your discussion section.",
    },
}


def _is_host(request: Request) -> bool:
    return request.client is not None and request.client.host in LOCAL_CLIENTS


def _require_host(request: Request) -> None:
    if not _is_host(request):
        raise HTTPException(403, "Available only on the computer running STAT.")


def _toolbar(request: Request) -> dict:
    host = _is_host(request)
    return {
        "is_host": host,
        "can_quit": host and request.app.state.quit is not None,
        "lan_url": request.app.state.lan_url if host else None,
    }


templates = Jinja2Templates(
    directory=PACKAGE_DIR / "templates", context_processors=[_toolbar]
)
templates.env.globals |= {
    "levels": GRANULAR_LEVELS,
    "min_pair_gap": MIN_PAIR_GAP,
    "conditions": CONDITIONS,
    "condition_text": CONDITION_TEXT,
    "default_discipline": DEFAULT_DISCIPLINE,
    "parity_pct": PARITY_PCT,
    "max_comma_glosses": MAX_COMMA_GLOSSES,
    "model_text": MODEL_TEXT,
    "window_quips": WINDOW_QUIPS,
    # A new stylesheet gets a new address, so the browser's cached copy is replaced.
    "css_version": (PACKAGE_DIR / "static" / "stat.css").stat().st_mtime_ns,
}
HOST_ONLY = [Depends(_require_host)]


def _require_stat_page(x_stat_request: Annotated[str | None, Header()] = None) -> None:
    # Another website cannot send this header without a refused CORS preflight.
    if x_stat_request is None:
        raise HTTPException(403, "Use the model controls in STAT.")


# Downloads change the host computer: only STAT's own page on it may control them.
MODEL_CONTROL = [*HOST_ONLY, Depends(_require_stat_page)]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _adaptation_record(
    result: AdaptationResult,
    participant_id: str,
    discipline: str | None = None,
    treatments: list[ItemTreatment] = (),
) -> dict:
    present = [k for k in result.keywords if k.in_source]
    # The control condition applies no drawer choice, so none is logged for it.
    chosen = {
        t.item.casefold(): t.treatment
        for t in treatments
        if result.condition != CONTROL
    }
    glosses = result.comparison.glosses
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
        "glossed_keywords": (
            glossed := json.dumps(
                [k.lemma for k in present if k.glossed], ensure_ascii=False
            )
        ),
        "comma_glossed_items": glossed,
        "missing_keywords": json.dumps(result.missing_keywords, ensure_ascii=False),
        **result.validation_metrics,
        **{
            name: _json(value) if isinstance(value, list | dict) else value
            for name, value in result.measures.items()
        },
        "discipline": discipline,
        "detected_glosses": _json(glosses),
        "preserved_titles": _json(result.preserved_titles),
        "keyword_outcomes": _json(
            [
                {
                    "keyword": k.keyword,
                    "lemma": k.lemma,
                    "cefr_level": k.cefr_level,
                    "treatment": chosen.get(k.keyword.casefold(), "auto"),
                    "glossed": k.glossed,
                    "gloss_detected": k.lemma in glosses,
                    "survived": k.survived,
                    "meaning": k.meaning,
                    "sense": k.sense.definition if k.sense else None,
                }
                for k in present
            ]
        ),
        "warnings": _json(result.warnings),
        "attempt_records": _json({
            "unfinished": result.unfinished, "time_limit_s": result.time_limit_s,
            "model_load": result.model_load, "attempts": result.attempt_log,
        }) if result.attempt_log else None,  # fmt: skip
        "measurement_version": MEASUREMENT_VERSION,
        "auto_explain_restored": (
            None if result.auto_explain is None else int(result.auto_explain)
        ),
        **result.model_dump(
            include={
                "source_text", "source_level", "selected_level", "i_plus_1",
                "target_level", "adapted_level", "original_word_count",
                "adapted_word_count", "word_diff_pct", "within_parity", "attempts",
            }
        ),
    }


# An approval copies these from its adaptation; its adapted_* columns are measured
# again, and the generated text's other measures are not carried over.
APPROVAL_COPIES = (
    "participant_id", "condition_group", "source_text_id", "source_text",
    "target_vocabulary_lemmas", "slm_model_name", "generation_latency_ms",
    "source_level", "selected_level", "i_plus_1", "target_level",
    "original_word_count", "discipline", "source_composite_score",
    "glossed_keywords", "preserved_titles", "auto_explain_restored",
    "source_lexical_score", *(f"source_{name}" for name in MEASURES),
)  # fmt: skip
# Raw and approved measures shown side by side on the result page.
COMPARED = (
    "adapted_level", "adapted_composite_score", "adapted_word_count", "word_diff_pct",
    "missing_keywords",
)  # fmt: skip
REVIEW_ONLY = {"id", "reviewer_id", "review_checklist", "text_edited", "ref_event_id"}
# Step 3 parts that describe the shown text version (templates/_shown.html macros).
SHOWN = ("warnings", "shown-measures", "keywords", "alignment", "approved-measures")


def pair_text(pair) -> str:
    """The pair check in one sentence, as the result page shows it."""
    if pair.status == "No partner yet":
        return "No partner yet."
    return (
        f"{pair.status}: i+1 text {pair.with_.level} ({pair.with_.composite:.2f}"
        f"{', approved' if pair.with_.approved else ''}) against “without i+1” text "
        f"{pair.without.level} ({pair.without.composite:.2f}"
        f"{', approved' if pair.without.approved else ''}), {pair.level_steps:+d} level "
        f"step(s), gap {pair.gap:+.2f}." + exposure_text(pair)
    )


def exposure_text(pair) -> str:
    """The input-exposure warning of a pair, or nothing when readers meet each
    keyword equally often."""
    if not pair.exposure:
        return ""
    return f" Input exposure differs: readers meet {'; '.join(pair.exposure)}."


def _loads(value: str | None, empty: object = ()) -> object:
    """A stored JSON column, or `empty` for a blank one."""
    return json.loads(value) if value else empty


def _result_view(adapter: Adapter, result: AdaptationResult) -> dict:
    """What Step 3 shows about a text just generated (the raw version)."""
    glosses = result.comparison.glosses
    return {
        "version": "raw", "approval_id": None, "edited": False,
        "text": result.adapted_text, "adapted_level": result.adapted_level,
        "warnings": result.warnings,
        "above": None if result.condition == CONTROL else result.above_target,
        "words": {
            "original": result.original_word_count, "adapted": result.adapted_word_count,
            "diff": result.word_diff, "pct": result.word_diff_pct,
            "within": result.within_parity,
        },
        "keywords": [
            {
                "keyword": k.keyword, "lemma": k.lemma, "cefr_level": k.cefr_level,
                "meaning": k.meaning, "sense": k.sense.label if k.sense else None,
                "secondary": bool(k.sense and k.sense.secondary),
                "multiword": bool(k.sense and k.sense.multiword), "glossed": k.glossed,
                "gloss": glosses.get(k.lemma, "none"), "in_source": k.in_source,
                "survived": k.survived,
            }
            for k in result.keywords
        ],
        "requested": sum(k.glossed for k in result.keywords),
        "comparison": result.comparison,
        "alignment": adapter.alignment(result.source_text, result.adapted_text),
        "compared": None,
    }  # fmt: skip


def _record_view(
    adapter: Adapter, store: StudyStore, record: dict, approval: dict | None
) -> dict:
    """What Step 3 shows about a logged adaptation: its latest approved text, else the
    generated one. Built from the stored rows, so the approval response, a reload and
    History show the same values. Only the words above the target, the glosses and the
    sentence matching are worked out again (they are not stored)."""
    shown = approval or record
    text, condition = shown["adapted_text"], record["condition_group"]
    lemmas = _loads(record["target_vocabulary_lemmas"], [])
    requested = _loads(record["glossed_keywords"], [])
    comparison = adapter.compare(record["source_text"], text, lemmas, requested, condition)
    survived = {o["lemma"]: o.get("survived") for o in _loads(shown["keyword_outcomes"])}
    original, count = record["original_word_count"], shown["adapted_word_count"]
    checked = condition != CONTROL and record["target_level"]
    compared = None
    if approval:
        pair = check_record(record, store.adaptations(), store.latest_approvals())
        compared = {
            "raw": {name: record[name] for name in COMPARED} | {
                "missing_keywords": _loads(record["missing_keywords"], []),
                "warnings": len(_loads(record["warnings"], [])),
            },
            "approved": {name: approval[name] for name in COMPARED} | {
                "missing_keywords": _loads(approval["missing_keywords"], []),
                "warnings": _loads(approval["warnings"], []),
            },
            "pair": None if pair is None else pair_text(pair),
        }  # fmt: skip
    return {
        "version": "approved" if approval else "raw",
        "approval_id": approval["id"] if approval else None,
        "edited": bool(approval and approval["text_edited"]),
        "text": text, "adapted_level": shown["adapted_level"],
        "warnings": _loads(shown["warnings"], []),
        "above": adapter.above_target(
            record["source_text"], text, lemmas, record["target_level"],
            _loads(record["preserved_titles"], []),
        ) if checked else None,
        "words": None if None in (original, count) else {  # rows from before 16 Dec
            "original": original, "adapted": count, "diff": count - original,
            "pct": shown["word_diff_pct"],
            "within": within_parity(original, count) if shown["within_parity"] is None
            else bool(shown["within_parity"]),
        },
        "keywords": [
            {
                "keyword": o.get("keyword") or o["lemma"], "lemma": o["lemma"],
                "cefr_level": o.get("cefr_level"), "meaning": o.get("meaning"),
                "sense": o.get("sense"), "secondary": False, "multiword": False,
                "glossed": bool(o.get("glossed")),
                "gloss": comparison.glosses.get(o["lemma"], "none"), "in_source": True,
                "survived": survived.get(o["lemma"], o.get("survived")),
            }
            for o in _loads(record["keyword_outcomes"])
        ],
        "requested": len(requested),
        "comparison": comparison,
        "alignment": adapter.alignment(record["source_text"], text),
        "compared": compared,
    }  # fmt: skip


def _sections(view: dict) -> dict[str, str]:
    """The HTML of every Step 3 part that describes the shown text."""
    macros = templates.get_template("_shown.html").module
    return {name: str(getattr(macros, name.replace("-", "_"))(view)) for name in SHOWN}


def _stored_result(record: dict) -> SimpleNamespace:
    """The facts of a logged adaptation that result.html shows besides the text."""
    return SimpleNamespace(
        condition=record["condition_group"], source_text=record["source_text"],
        source_level=record["source_level"], selected_level=record["selected_level"],
        i_plus_1=bool(record["i_plus_1"]), target_level=record["target_level"],
        adapted_level=record["adapted_level"],
        original_word_count=record["original_word_count"],
        model=record["slm_model_name"], attempts=record["attempts"],
        latency_ms=record["generation_latency_ms"],
    )  # fmt: skip


def parse_repairs(raw: str) -> str | None:
    """The Step 1 repair list as logged: JSON, or None if the form sent none."""
    if not raw.strip():
        return None
    try:
        repairs = TypeAdapter(list[TextRepair]).validate_json(raw)
    except ValidationError as error:
        raise ValueError("The list of text repairs was not valid.") from error
    return _json([repair.record() for repair in repairs])


def _complete(adapter: Adapter, row: dict, cache: dict) -> dict:
    """A copy of an adaptation or approval row with every measure it lacks worked out
    in memory, for rows logged before the measure existed. The log is never written.
    `cache` holds results by text, so a source shared by several rows is measured once.
    """
    if row.get("source_text") is None or row.get("adapted_text") is None:
        return row  # a reading event
    row = dict(row)
    lemmas = json.loads(row["target_vocabulary_lemmas"] or "[]")
    if row["event_type"] == "adaptation" and row["source_composite_score"] is None:
        measured = adapter.remeasure(
            row["source_text"], row["adapted_text"], lemmas, row["condition_group"]
        )
        row |= {
            name: _json(value) if isinstance(value, list | dict) else value
            for name, value in measured.items()
            if row[name] is None
        }
    for prefix in ("source", "adapted"):
        text = row[f"{prefix}_text"]
        if row.get(f"{prefix}_target_counts") is None:  # measured before Session 4
            key = ("describe", text, tuple(lemmas))
            if key not in cache:
                cache[key] = adapter.describe(text, lemmas)
            row |= {
                name: _json(value) if isinstance(value, dict) else value
                for name, value in prefixed(prefix, cache[key]).items()
                if row.get(name) is None
            }
        if row.get(f"{prefix}_lexical_score") is None:
            key = ("lexical", text)
            if key not in cache:
                cache[key] = adapter.lexical_score(text)
            row[f"{prefix}_lexical_score"] = cache[key]
    return row


def _completed(request: Request) -> tuple[list[dict], dict[int, dict]]:
    """Every adaptation and its latest approval, with missing measures worked out."""
    adapter, store, cache = request.app.state.adapter, request.app.state.store, {}
    records = [_complete(adapter, row, cache) for row in store.adaptations()]
    approvals = {
        ref: _complete(adapter, row, cache) for ref, row in store.latest_approvals().items()
    }
    return records, approvals


def _step1_model(store: StudyStore) -> str:
    """Step 1's model: the one the most recent adaptation used, if it is still
    installed, else the default. Step 2 then rarely has to swap models."""
    recent = store.latest_model()
    return recent if recent and recent in (ollama_models.installed_models() or ()) else MODEL


def _download(content: str | bytes, media_type: str, name: str) -> Response:
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def _record(request: Request, event_id: int) -> dict:
    """The logged adaptation with this id, else 404."""
    record = request.app.state.store.get(event_id)
    if record is None or record["event_type"] != "adaptation":
        raise HTTPException(404, "No adaptation with this id.")
    return record


def create_app(
    profiler: LexicalProfiler | None = None,
    client: ChatClient | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        def connect() -> None:
            """Generate on the model server that is currently configured."""
            url = ollama_models.OLLAMA_URL
            app.state.adapter = Adapter(
                profiler or get_profiler(),
                client
                or (
                    OpenAIChat(url, OLLAMA_TIMEOUT_S)
                    if ollama_models.is_openai(url)
                    else OllamaChat(url, OLLAMA_TIMEOUT_S)
                ),
            )

        app.state.connect = connect
        connect()
        app.state.store = StudyStore(db_path or DEFAULT_DB_PATH)
        yield
        app.state.downloads.cancel()

    app = FastAPI(title="STAT — Smart Text Adaptation Tool", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
    # Set by the launcher: what Quit STAT does, and the --lan address.
    app.state.quit = None
    app.state.lan_url = None
    app.state.downloads = ollama_models.ModelDownloads()

    def error_page(request: Request, message: str, status: int, text: str):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"error": message, "text": text},
            status_code=status,
        )

    # Plain `def` routes run in a thread pool, so slow model calls do not block.

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, record_id: int | None = None):
        text = ""
        if record_id is not None:  # reopen a saved source text
            _require_host(request)
            text = _record(request, record_id)["source_text"]
        return templates.TemplateResponse(request, "index.html", {"text": text})

    @app.post("/analyze", response_class=HTMLResponse)
    def analyze(
        request: Request,
        text: Annotated[str, Form()] = "",
        repair_flips: Annotated[str, Form()] = "",
    ):
        try:
            flips = [int(i) for i in repair_flips.split(",") if i.strip().isdigit()]
            analysis = request.app.state.adapter.analyze(
                text, flips, _step1_model(request.app.state.store)
            )
        except ValueError as error:
            return error_page(request, str(error), 422, text)
        return templates.TemplateResponse(
            request,
            "analysis.html",
            {"analysis": analysis, "models": MODELS},
        )

    @app.post("/adapt", response_class=HTMLResponse)
    def adapt(
        request: Request,
        source_text: Annotated[str, Form()] = "",
        target_level: Annotated[str, Form()] = "",
        protected_keywords: Annotated[str, Form()] = "",
        item_treatments: Annotated[str, Form()] = "",
        preserved_titles: Annotated[str, Form()] = "",
        participant_id: Annotated[str, Form()] = "",
        condition_group: Annotated[str, Form()] = "",
        model: Annotated[str, Form()] = "",
        custom_model: Annotated[str, Form()] = "",
        discipline: Annotated[str, Form()] = "",
        text_repairs: Annotated[str, Form()] = "",
        auto_explain: Annotated[str, Form()] = "",
    ):
        participant_id = participant_id.strip()
        discipline = " ".join(discipline.split())[:MAX_DISCIPLINE_CHARS] or None
        try:
            if not PARTICIPANT_ID.fullmatch(participant_id):
                raise ValueError(
                    "Participant ID must be 1-64 letters, digits, '-' or '_', "
                    "starting with a letter or digit."
                )
            treatments = parse_treatments(item_treatments)
            repairs = parse_repairs(text_repairs)
            result = request.app.state.adapter.adapt(
                source_text,
                target_level or None,
                # The condition fixes i+1; the checkbox in the form cannot override it.
                condition_group == EXPERIMENTAL_I_PLUS_1,
                parse_keywords(protected_keywords),
                condition_group,
                model.strip() or custom_model.strip() or MODEL,  # Custom card: no preset
                treatments,
                parse_titles(preserved_titles),
                auto_explain=auto_explain == "1",  # off unless the box is ticked
            )
        except ValueError as error:
            return error_page(request, str(error), 422, source_text)
        except AdapterError as error:
            status = (
                503 if isinstance(error, OllamaUnavailable)
                else 504 if isinstance(error, TimeLimitReached)
                else 502
            )  # fmt: skip
            return error_page(request, str(error), status, source_text)
        record = _adaptation_record(result, participant_id, discipline, treatments) | {
            "text_repairs": repairs
        }
        store = request.app.state.store
        event_id = store.append(record)
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "result": result,
                "view": _result_view(request.app.state.adapter, result),
                "participant_id": participant_id,
                "event_id": event_id,
                "discipline": discipline,
                "fit": target_fit(record),
                "pair": check_record(store.get(event_id), store.adaptations()),
            },
        )

    @app.post("/reading")
    def reading(
        request: Request,
        event_id: Annotated[int, Form()],
        reading_duration_ms: Annotated[int, Form(ge=0, le=86_400_000)],
        interaction_count: Annotated[int, Form(ge=0, le=1_000_000)],
        shown_event_id: Annotated[int | None, Form()] = None,
    ):
        store = request.app.state.store
        source = _record(request, event_id)
        # The reading view shows the latest approved text, else the generated one.
        approvals = store.approvals(event_id)
        shown = approvals[-1] if approvals else source
        if shown_event_id is not None and shown_event_id != shown["id"]:
            raise HTTPException(
                409, "A newer approved text exists. Reload the result before reading."
            )
        row = {k: v for k, v in shown.items() if k not in REVIEW_ONLY}
        new_id = store.append(
            row
            | {
                "event_type": "reading",
                "ref_event_id": event_id,
                "session_timestamp_utc": _now(),
                "reading_duration_ms": reading_duration_ms,
                "interaction_count": interaction_count,
                "shown_version": "approved" if approvals else "raw",
                "shown_event_id": shown["id"],
            }
        )
        return {"logged": True, "id": new_id}

    @app.post("/approve", dependencies=[*HOST_ONLY, Depends(_require_stat_page)])
    def approve(
        request: Request,
        event_id: Annotated[int, Form()],
        reviewer_id: Annotated[str, Form()] = "",
        text: Annotated[str, Form()] = "",
        no_added_sentences: Annotated[str, Form()] = "",
        no_missing_details: Annotated[str, Form()] = "",
        no_changed_facts: Annotated[str, Form()] = "",
        no_broken_fixed_expressions: Annotated[str, Form()] = "",
    ):
        """Append an approval event; the adaptation row itself is never changed."""
        record = _record(request, event_id)
        ticks = {
            "no_added_sentences": no_added_sentences == "1",
            "no_missing_details": no_missing_details == "1",
            "no_changed_facts": no_changed_facts == "1",
            "no_broken_fixed_expressions": no_broken_fixed_expressions == "1",
        }
        reviewer_id = reviewer_id.strip()
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not all(ticks.values()):
            raise HTTPException(422, "Tick all four checklist items before approving.")
        if not PARTICIPANT_ID.fullmatch(reviewer_id):
            raise HTTPException(
                422, "Reviewer ID must be 1-64 letters, digits, '-' or '_'."
            )
        if not text:
            raise HTTPException(422, "The text to approve is empty.")
        edited = text != record["adapted_text"].strip()
        if edited and record["condition_group"] == CONTROL:
            raise HTTPException(422, "Control can be approved but not edited.")
        measured = request.app.state.adapter.review(
            record["source_text"],
            text,
            json.loads(record["target_vocabulary_lemmas"]),
            record["condition_group"],
            record["target_level"],
            json.loads(record["preserved_titles"] or "[]"),
        )
        approval = {name: record[name] for name in APPROVAL_COPIES} | {
            "event_type": "approval",
            "ref_event_id": event_id,
            "session_timestamp_utc": _now(),
            "adapted_text": text,
            "reviewer_id": reviewer_id,
            "review_checklist": _json(ticks),
            "text_edited": int(edited),
            "measurement_version": MEASUREMENT_VERSION,
            **{
                name: _json(value) if isinstance(value, list | dict) else value
                for name, value in measured.items()
            },
        }
        store = request.app.state.store
        approval_id = store.append(approval)
        view = _record_view(
            request.app.state.adapter, store, record, store.get(approval_id)
        )
        # The whole "What changed" block, measured again on the approved text.
        changes = templates.get_template("_changes.html").render(
            comparison=view["comparison"],
            before_level=record["source_level"],
            after_level=measured["adapted_level"],
            version="approved",
        )
        return {
            "approval_id": approval_id,
            "text": text,
            "edited": edited,
            **view["compared"],  # raw, approved and pair, as a reload shows them
            "changes_html": changes,
            "sections": _sections(view),
            "adapted_level": view["adapted_level"],
        }

    @app.get("/result/{event_id}", response_class=HTMLResponse, dependencies=HOST_ONLY)
    def result_page(request: Request, event_id: int):
        """Step 3 for a logged adaptation, showing its latest approved text if any.

        The result screen's address after an adaptation, so a reload reads the log
        instead of sending the form again.
        """
        store = request.app.state.store
        record = _record(request, event_id)
        approvals = store.approvals(event_id)
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "result": _stored_result(record),
                "view": _record_view(
                    request.app.state.adapter, store, record,
                    approvals[-1] if approvals else None,
                ),
                "participant_id": record["participant_id"],
                "event_id": event_id,
                "discipline": record["discipline"],
                "fit": target_fit(record),
                "pair": check_record(record, store.adaptations()),
            },
        )

    @app.get("/api/models/status")
    def model_status(request: Request):
        installed = ollama_models.installed_models()
        return {
            "default": MODEL,
            "url": ollama_models.OLLAMA_URL if _is_host(request) else None,
            "ollama_available": installed is not None,
            "installed": None if installed is None else sorted(installed),
            "downloadable": not ollama_models.is_openai(ollama_models.OLLAMA_URL),
            "models": [
                {
                    "name": name,
                    "installed": None if installed is None else name in installed,
                }
                for name in MODELS
            ],
            "download": request.app.state.downloads.snapshot(),
        }

    @app.post("/api/models/pull", dependencies=MODEL_CONTROL)
    def pull_model(request: Request, model: Annotated[str, Form()]):
        model = model.strip()
        if not MODEL_NAME.fullmatch(model):
            raise HTTPException(422, "Enter a model name without spaces.")
        if ollama_models.is_openai(ollama_models.OLLAMA_URL):
            raise HTTPException(422, "An OpenAI-compatible server cannot download models.")
        if model in (ollama_models.installed_models() or ()):
            return {"started": False}
        if not request.app.state.downloads.start(model):
            raise HTTPException(409, "Another model is downloading. Wait or cancel it.")
        return {"started": True}

    @app.post("/api/models/cancel", dependencies=MODEL_CONTROL)
    def cancel_model(request: Request):
        request.app.state.downloads.cancel()
        return {"cancelled": True}

    # Decides where texts are sent, so it is guarded like the downloads.
    @app.post("/api/ollama", dependencies=MODEL_CONTROL)
    def use_ollama(request: Request, url: Annotated[str, Form()] = ""):
        try:
            url = (
                ollama_models.normalize_url(url)
                if url.strip()
                else ollama_models.DEFAULT_URL
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        # This computer is always accepted, so a remote server can be left behind.
        if url != ollama_models.DEFAULT_URL:
            if not (found := ollama_models.resolve(url)):
                raise HTTPException(
                    502, f"No Ollama or OpenAI-compatible (/v1) server answers at {url}."
                )
            url = found
        if url != ollama_models.OLLAMA_URL:
            request.app.state.downloads.cancel()
            ollama_models.OLLAMA_URL = url
            request.app.state.connect()
        return {"url": url}

    @app.get("/api/history", dependencies=HOST_ONLY)
    def history(request: Request):
        return request.app.state.store.history()

    @app.get("/api/history/{record_id}", dependencies=HOST_ONLY)
    def history_record(request: Request, record_id: int):
        store = request.app.state.store
        approvals = store.approvals(record_id)
        record = _record(request, record_id) | {"approvals": approvals}
        # The latest approved text, else the generated one, measured as Step 3 shows
        # it; the logged columns are unchanged.
        view = _record_view(
            request.app.state.adapter, store, record, approvals[-1] if approvals else None
        )
        return record | {
            "comparison": view["comparison"].model_dump(),
            "shown": {
                "version": view["version"], "approval_id": view["approval_id"],
                "text": view["text"], "sections": _sections(view),
            },
        }

    @app.post("/quit", dependencies=HOST_ONLY)
    def quit_stat(
        request: Request, x_stat_quit: Annotated[str | None, Header()] = None
    ):
        # Another website cannot send this header without a refused CORS preflight.
        if x_stat_quit is None:
            raise HTTPException(403, "Use the Quit STAT button.")
        if request.app.state.quit is None:
            raise HTTPException(404, "This server was not started by the launcher.")
        request.app.state.quit()
        return {"quitting": True}

    @app.get("/admin/export.xlsx", dependencies=HOST_ONLY)
    def export_xlsx(request: Request):
        name = f"STAT_study_export_{datetime.now():%Y-%m-%d}.xlsx"
        return _download(exporter.workbook(*_completed(request)), exporter.XLSX_TYPE, name)

    # The flat log of every event, reading times included, for scripts and tests.
    @app.get("/admin/export.csv", dependencies=HOST_ONLY)
    def export_csv(request: Request):
        adapter, store, cache = request.app.state.adapter, request.app.state.store, {}
        rows = [_complete(adapter, row, cache) for row in store.events()]
        return _download(store.export_csv(rows), CSV_TYPE, "study_records.csv")

    # The measures for GNU PSPP (which cannot read .xlsx) and the syntax to read them.
    @app.get("/admin/export_pspp.csv", dependencies=HOST_ONLY)
    def export_pspp(request: Request):
        return _download(pspp.data_csv(*_completed(request)), CSV_TYPE, pspp.CSV_NAME)

    @app.get("/admin/export_pspp.sps", dependencies=HOST_ONLY)
    def export_pspp_syntax(request: Request):
        return _download(pspp.syntax(), "text/plain; charset=utf-8", pspp.SPS_NAME)

    # Every passage once, named by its text file ID, for TAALES, TAALED or reading.
    @app.get("/admin/export_texts.zip", dependencies=HOST_ONLY)
    def export_texts(request: Request):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            texts = {}
            for row in request.app.state.store.events():
                for text in (row["source_text"], row["adapted_text"]):
                    if text is not None:
                        texts[text_file_id(text)] = lf_text(text)
            for name, text in sorted(texts.items()):
                archive.writestr(f"{name}.txt", text.encode("utf-8"))
        return _download(buffer.getvalue(), "application/zip", "STAT_texts.zip")

    return app


app = create_app()
