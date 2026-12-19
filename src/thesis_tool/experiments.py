"""Rehaul Stage 1: switches for the changes under test, every one off by default.

Only `scripts/run_stress.py` turns them on; the STAT screen never does. With every
switch off, STAT sends the same prompts and ranks and delivers the same texts as at
commit c78311c (tests/test_experiments.py checks this on saved prompts).

    draft       E1: the second attempt is a conversation that shows the model its
                own first draft before the correction.
    paragraphs  E2: one required reply key per paragraph of a block.
    third_pass  E1b (with draft): a third attempt that is not needed to restore
                keywords corrects the latest draft once more.
    copy_rule   E4: when lowering the level, source sentences kept nearly unchanged
                and still hard replace the two whole-text copy checks.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Experiments:
    draft: bool = False
    paragraphs: bool = False
    third_pass: bool = False
    copy_rule: bool = False

    def __post_init__(self) -> None:
        if self.third_pass and not self.draft:
            raise ValueError("third_pass corrects the latest draft: it needs draft.")

    def switches(self) -> dict[str, bool]:
        return asdict(self)


VERSIONS = {
    "E0": Experiments(),
    "E1": Experiments(draft=True),
    "E1b": Experiments(draft=True, third_pass=True),
    "E2": Experiments(paragraphs=True),
    "E4": Experiments(copy_rule=True),
    "ALL": Experiments(draft=True, paragraphs=True, third_pass=True, copy_rule=True),
}
