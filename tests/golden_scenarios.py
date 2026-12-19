"""Rehaul Stage 1 Part A: fixed scenarios whose prompts and results were saved at
commit c78311c (tests/golden/e0_prompts.json), before any Stage 1 change.

Each scenario runs the adapter with a fake model and a clock that never moves, so
every message sent, every option, every attempt and the whole result can be
compared with the saved copy. All texts are invented.
"""

from fakes import FakeOllama
from test_adapter import (
    DROPPED,
    GLOSSED_REWRITE,
    NEAR_COPY,
    NEAR_SOURCE,
    RECOVERED,
    REWRITE,
    SOURCE,
    reply,
)

from thesis_tool.adapter import Adapter, ItemTreatment

# Three invented paragraphs well above A2, lowered to A2 (and A2+ for i+1).
ARTICLE = (
    "The municipal council has approved an ambitious proposal to transform the "
    "derelict railway depot into a community garden. Residents had campaigned "
    "persistently for several years, arguing that the neighbourhood lacked "
    "accessible green space.\n\n"
    "Critics initially questioned whether the contaminated soil could ever sustain "
    "vegetables, and some predicted that the project would collapse within a year. "
    "Engineers nevertheless proposed raised beds filled with imported compost, "
    "which would never touch the original ground.\n\n"
    "If the first season succeeds, the council may extend the scheme to two other "
    "abandoned sites by 2028. Volunteers will probably organise workshops on "
    "composting and seasonal planting for local schools."
)
# The model merges the paragraphs and keeps some hard words.
ARTICLE_MERGED = (
    "The town council has said yes to a big plan to turn the old railway depot into "
    "a garden for everyone. People who live there asked for this for several years, "
    "because the area had no green space. Some people first asked if the dirty soil "
    "could ever grow vegetables, and some said the project would fail within a "
    "year. Engineers still planned raised beds with compost from outside, which "
    "would never touch the old ground. If the first season goes well, the council "
    "may use the plan at two other empty places by 2028. Volunteers will probably "
    "run classes on compost and planting for local schools."
)
ARTICLE_KEPT = ARTICLE_MERGED.replace("dirty soil", "contaminated soil")
ARTICLE_SPLIT = ARTICLE_MERGED.replace(
    "green space. ", "green space.\n\n"
).replace("old ground. ", "old ground.\n\n")

SCENARIOS = {
    "accepted_first": dict(replies=[reply(REWRITE)], level="B1", keywords=["meticulous"]),
    "invalid_then_valid": dict(replies=["not json", reply(REWRITE)], level="B1"),
    "leak_keywords_repair": dict(
        replies=[reply(REWRITE.replace("truly awful", "in your own words")),
                 reply(DROPPED), reply(RECOVERED)],
        level="B1", keywords=["meticulous"],
    ),
    "dropped_twice_repair": dict(
        replies=[reply(DROPPED), reply(DROPPED), reply(RECOVERED)],
        level="B1", keywords=["meticulous"],
    ),
    "copy_then_rewrite": dict(replies=[reply(SOURCE), reply(REWRITE)], level="B1"),
    "near_copy": dict(
        replies=[reply(NEAR_COPY), reply(NEAR_COPY)], text=NEAR_SOURCE, level="A2+"
    ),
    "glossed": dict(
        replies=[reply(GLOSSED_REWRITE)] * 3, level="B1",
        treatments=[ItemTreatment(item="plausible", treatment="comma")],
    ),
    "glossed_auto_explain": dict(
        replies=[reply(DROPPED), reply(DROPPED), reply(RECOVERED)],
        level="B1", keywords=["meticulous"], auto_explain=True,
    ),
    "paragraphs_merged_a2": dict(
        replies=[reply(ARTICLE_MERGED), reply(ARTICLE_KEPT)], text=ARTICLE, level="A2",
        keywords=["compost", "depot"],
    ),
    "paragraphs_split_i_plus_1": dict(
        replies=[reply(ARTICLE_SPLIT), reply(ARTICLE_MERGED)], text=ARTICLE,
        level="A2", i_plus_1=True, keywords=["compost"],
    ),
    "paragraphs_copy_a2": dict(
        replies=[reply(ARTICLE), reply(ARTICLE_MERGED)], text=ARTICLE, level="A2",
    ),
    "control": dict(replies=[], level="A2", condition="control", keywords=["compost"]),
}

SPARE = 8  # extra replies, so a branch may ask more than its scenario lists


def run_scenario(profiler, name: str, **adapter_options) -> dict:
    """The messages sent and the whole result of one scenario, as plain data."""
    options = dict(SCENARIOS[name])
    replies = options.pop("replies")
    spare = [replies[-1]] * SPARE if replies else []
    client = FakeOllama(*replies, *spare)
    i_plus_1 = options.pop("i_plus_1", False)
    condition = options.pop("condition", None) or (
        "experimental_i_plus_1" if i_plus_1 else "experimental_without_i_plus_1"
    )
    adapter = Adapter(profiler, client, clock=lambda: 1000.0, **adapter_options)
    result = adapter.adapt(
        options.pop("text", SOURCE), options.pop("level"), i_plus_1,
        list(options.pop("keywords", [])), condition,
        treatments=list(options.pop("treatments", [])),
        auto_explain=options.pop("auto_explain", False),
    )  # fmt: skip
    assert not options, options
    calls = [
        {key: value for key, value in call.items() if key != "keep_alive"}
        for call in client.calls
    ]
    return {
        "calls": calls,
        "result": result.model_dump(mode="json", exclude={"latency_ms"}),
    }
