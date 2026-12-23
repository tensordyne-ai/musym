# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Reads musym-bench answer files and classifies how one answer relates to another (bench/TOOLS.md, Answers)."""

import dataclasses
import pathlib
import re
from collections import Counter

LITERAL = re.compile(r"-?\d+")
UNANSWERED = {"!error", "!invalid", "!timeout", "!unparsed", "!unrepresentable", "!unsupported"}
SIGN_RANGES = {
    "Negative": (None, -1),
    "NonPositive": (None, 0),
    "Zero": (0, 0),
    "NonNegative": (0, None),
    "Positive": (1, None),
    "Indeterminate": (None, None),
}


class CorpusMismatchError(ValueError):
    """Two answer files that do not answer the same corpus."""


@dataclasses.dataclass(frozen=True)
class Setup:
    """Setup shared by queries with the same fact list."""

    kind: str
    payer: int
    """The 1-based corpus line of the query whose time includes this setup."""
    nanoseconds: int

    def __str__(self) -> str:
        """Its text in an answer file's fifth column."""
        return f"{self.kind}@{self.payer}:{self.nanoseconds}"


@dataclasses.dataclass
class Answer:
    """One line of an answer file."""

    kind: str
    nanoseconds: int
    text: str
    setups: tuple[Setup, ...] = ()
    """All shared setup used by this query."""

    @property
    def answered(self) -> bool:
        """Whether the result counts as an answer.

        Failure markers, including ranges with failure markers at both ends, do not count.
        """
        if self.text in UNANSWERED:
            return False
        return self.kind != "range" or not all(end.startswith("!") for end in self.text.split(","))


def answers_path(out: pathlib.Path, corpus: str, answerer: str, normalized: bool) -> pathlib.Path:
    """Path to the raw or normalized answers for one engine and corpus."""
    return out / f"{corpus}.{answerer}.{'normalized' if normalized else 'answers'}"


def write_answers(path: pathlib.Path, header: str, answers: list[Answer]) -> None:
    """Writes an answer file: `# header`, then the line number, kind, nanoseconds, answer and any setups per query."""
    with path.open("w") as out:
        out.write(f"# {header}\n")
        for line, answer in enumerate(answers, 1):
            columns = [str(line), answer.kind, str(answer.nanoseconds), answer.text]
            if answer.setups:
                columns.append(",".join(map(str, answer.setups)))
            out.write("\t".join(columns) + "\n")


def isolated_path(out: pathlib.Path, corpus: str, answerer: str) -> pathlib.Path:
    """Where `run` writes the isolated answers of one musym answerer to one corpus."""
    return out / f"{corpus}.{answerer}.isolated.answers"


def full_path(out: pathlib.Path, corpus: str, answerer: str) -> pathlib.Path:
    """Where `run` writes one answerer's answers to one corpus with full times (`--timing full`)."""
    return out / f"{corpus}.{answerer}.full.answers"


def read_setups(column: str) -> tuple[Setup, ...]:
    """The setups of an answer file's fifth column."""
    setups = []
    for text in column.split(","):
        kind, payer, nanoseconds = re.split("[@:]", text)
        setups.append(Setup(kind, int(payer), int(nanoseconds)))
    return tuple(setups)


def total_time(answers: list[Answer], chosen: list[int]) -> int:
    """Sum the selected query times in nanoseconds, counting each shared setup once.

    Add setup time separately only when the query that includes it is outside the selection.
    """
    selected_lines = {index + 1 for index in chosen}
    extra_setups = {setup for index in chosen for setup in answers[index].setups if setup.payer not in selected_lines}
    return sum(answers[index].nanoseconds for index in chosen) + sum(setup.nanoseconds for setup in extra_setups)


def read_answers(path: pathlib.Path) -> list[Answer]:
    """Read the answers in corpus order, skipping the file header."""
    answers = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        _line, kind, nanoseconds, text, *setups = line.split("\t")
        answers.append(Answer(kind, int(nanoseconds), text, read_setups(*setups) if setups else ()))
    return answers


def range_ends(text: str) -> tuple[int | None, int | None]:
    """The ends of a range or sign answer, with None for ends without a finite bound."""
    if text in SIGN_RANGES:
        return SIGN_RANGES[text]
    low, high = text.split(",")
    return (int(low) if LITERAL.fullmatch(low) else None, int(high) if LITERAL.fullmatch(high) else None)


def sign_of(low: int | None, high: int | None) -> str:
    """The sign name of a range."""
    if low is not None and low > 0:
        return "Positive"
    if high is not None and high < 0:
        return "Negative"
    if low == 0 and high == 0:
        return "Zero"
    if low == 0:
        return "NonNegative"
    return "NonPositive" if high == 0 else "Indeterminate"


def compare_ranges(baseline: str, other: str) -> str:
    """How the other range relates to the baseline range: equal, tighter, looser, mixed or DISJOINT."""
    (base_low, base_high), (low, high) = range_ends(baseline), range_ends(other)
    if (low is not None and base_high is not None and low > base_high) or (
        high is not None and base_low is not None and high < base_low
    ):
        return "DISJOINT"
    tighter = (low is not None and (base_low is None or low > base_low)) or (
        high is not None and (base_high is None or high < base_high)
    )
    looser = (base_low is not None and (low is None or low < base_low)) or (
        base_high is not None and (high is None or high > base_high)
    )
    if tighter and looser:
        return "tighter at one end, looser at the other"
    return "tighter" if tighter else "looser" if looser else "equal"


def classify(baseline: Answer, other: Answer) -> list[str]:
    """The classes of one query: how the other answer relates to the baseline answer."""
    kind = baseline.kind
    if not baseline.answered or not other.answered:
        side = (
            "both" if not baseline.answered and not other.answered else "baseline" if not baseline.answered else "other"
        )
        return [f"{kind}: unanswered by {side}"]
    if kind == "prove":
        decided, other_decided = baseline.text != "Indeterminate", other.text != "Indeterminate"
        if decided and other_decided:
            return ["prove: agree" if baseline.text == other.text else "prove: CONFLICT"]
        if decided or other_decided:
            return ["prove: only baseline decides" if decided else "prove: only other decides"]
        return ["prove: both undecided"]
    if kind in ("range", "sign"):
        return [f"{kind}: {compare_ranges(baseline.text, other.text)}"]
    literal, other_literal = LITERAL.fullmatch(baseline.text), LITERAL.fullmatch(other.text)
    if literal and other_literal:
        fold = "canon: both fold, agree" if baseline.text == other.text else "canon: both fold, CONFLICT"
    elif literal or other_literal:
        fold = "canon: only baseline folds" if literal else "canon: only other folds"
    else:
        fold = "canon: neither folds"
    if baseline.text == other.text:
        form = "canon form: equal"
    elif "exactdiv" in baseline.text and "exactdiv" not in other.text:
        form = "canon form: differs, the baseline has an exact division"
    else:
        form = "canon form: differs"
    return [fold, form]


def answered_by_both(first: list[Answer], second: list[Answer]) -> list[int]:
    """The indices of the queries that both sides answered."""
    return [i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a.answered and b.answered]


def compare(baseline: list[Answer], other: list[Answer]) -> tuple[Counter, dict[str, int]]:
    """The class counts of every query, and each side's `total_time` over the queries both sides answered.

    Raises CorpusMismatchError if the lists differ in length or a query's kind.
    """
    if len(baseline) != len(other) or any(b.kind != o.kind for b, o in zip(baseline, other, strict=True)):
        raise CorpusMismatchError("the answer files are not of the same corpus")
    classes: Counter = Counter()
    for base, answer in zip(baseline, other, strict=True):
        classes.update(classify(base, answer))
    both = answered_by_both(baseline, other)
    return classes, {"baseline": total_time(baseline, both), "other": total_time(other, both)}


def read_invalid(path: pathlib.Path | None) -> set[tuple[str, str, int]]:
    """The answers known to be invalid, as (corpus, answerer, line): one per line of `path`, tab-separated."""
    if path is None:
        return set()
    rows = [line.split("\t") for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return {(corpus, answerer, int(line)) for corpus, answerer, line in rows}
