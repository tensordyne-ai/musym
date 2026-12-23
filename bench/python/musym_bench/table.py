# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Compare the answerers on each corpus. See “Report” in bench/TOOLS.md."""

# ruff: noqa: T201  # prints the tables of a command-line tool

import json
import pathlib
from collections import Counter
from collections.abc import Callable

from musym_bench.answers import (
    LITERAL,
    Answer,
    CorpusMismatchError,
    answered_by_both,
    answers_path,
    compare,
    full_path,
    isolated_path,
    range_ends,
    read_answers,
    total_time,
)


class MissingAnswersError(ValueError):
    """The baseline answerer has no results for this corpus."""


# Each aspect of the report: the query kind, its name, and the classes of `classify` in which the other answer, or the
# baseline answer, is the stronger one.
ASPECTS = [
    ("prove", "proofs decided", "prove: only other decides", "prove: only baseline decides"),
    ("range", "ranges", "range: tighter", "range: looser"),
    ("sign", "signs", "sign: tighter", "sign: looser"),
    ("canon", "literal folds", "canon: only other folds", "canon: only baseline folds"),
]

MIXED = "tighter at one end, looser at the other"


# Answers per corpus and answerer, and the classes and times of each pair of answerers to a corpus.
Data = dict[str, dict[str, list[Answer]]]

Pairs = dict[tuple[str, str, str], tuple[Counter, dict[str, int]]]


def is_decisive(answer: Answer) -> bool:
    """Whether the answer decides a proof, folds an expression to a literal or gives a finite bound."""
    if not answer.answered:
        return False
    if answer.kind == "prove":
        return answer.text != "Indeterminate"
    if answer.kind == "canon":
        return bool(LITERAL.fullmatch(answer.text))
    return range_ends(answer.text) != (None, None)


def falls_short(kind: str, answers: list[Answer]) -> list[bool]:
    """Whether each answer to one query is weaker than the best of them.

    The best proof or fold is any answer that decides or folds; the best range is the intersection of all ranges. An
    unanswered query falls short of a decided proof, a literal fold or a finite range end, and ties with
    `Indeterminate`, a non-literal form or an unbounded range. Answers that conflict all fall short, whatever the kind:
    none of them is known to be the best one.
    """
    if kind in ("prove", "canon"):
        strong = [is_decisive(answer) for answer in answers]
        if len({answer.text for answer, is_strong in zip(answers, strong, strict=True) if is_strong}) > 1:
            return [True] * len(answers)
        return [any(strong) and not is_strong for is_strong in strong]
    ends = [range_ends(answer.text) if answer.answered else (None, None) for answer in answers]
    lows = [low for low, _high in ends if low is not None]
    highs = [high for _low, high in ends if high is not None]
    best = (max(lows, default=None), min(highs, default=None))
    return [end != best for end in ends]


def shortfalls(kind: str, answers: dict[str, list[Answer]]) -> tuple[int, int, Counter, Counter]:
    """Count shortfalls for queries of the given kind.

    Return the total query count, the number with at least one shortfall, and two counts per answerer: how often it
    fell short and how often it alone matched the best result.
    """
    names = list(answers)
    queries = shortfall = 0
    misses: Counter = Counter()
    unique: Counter = Counter()
    for index, answer in enumerate(answers[names[0]]):
        if answer.kind != kind:
            continue
        queries += 1
        short = falls_short(kind, [answers[name][index] for name in names])
        if not any(short):
            continue
        shortfall += 1
        misses.update(name for name, is_short in zip(names, short, strict=True) if is_short)
        best = [name for name, is_short in zip(names, short, strict=True) if not is_short]
        if len(best) == 1:
            unique[best[0]] += 1
    return queries, shortfall, misses, unique


def speed(seconds: float, baseline_seconds: float) -> str:
    """How many times faster or slower `seconds` is than `baseline_seconds`."""
    if not seconds or not baseline_seconds:
        return "-"
    faster = seconds <= baseline_seconds
    ratio = baseline_seconds / seconds if faster else seconds / baseline_seconds
    return (f"{ratio:.1f}x" if ratio < 10 else f"{ratio:,.0f}x") + (" faster" if faster else " slower")


def print_rows(label: str, columns: list[str], rows: list[tuple[str, list[str]]]) -> None:
    """Prints a Markdown table with a label column."""
    print(f"| {label} | " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for name, cells in rows:
        print(f"| {name} | " + " | ".join(cells) + " |")


def per_corpus(data: Data, answerers: list[str], corpora: list[str], cell: Callable[[str, str], str]) -> list:
    """One row per answerer, one `cell(corpus, answerer)` per corpus, and `-` where the answerer has no answers."""
    return [(a, [cell(c, a) if a in data[c] else "-" for c in corpora]) for a in answerers]


def print_shortfalls(data: Data, answerers: list[str], corpora: list[str]) -> None:
    """Prints, per aspect, how often each answerer falls short of the best answer."""
    for kind, name, _stronger, _weaker in ASPECTS:
        counts = {corpus: shortfalls(kind, data[corpus]) for corpus in corpora}

        def cell(corpus: str, answerer: str, counts: dict = counts) -> str:
            _queries, _shortfall, misses, unique = counts[corpus]
            miss = f"{misses[answerer]:,}"
            fewest = min(misses[other] for other in data[corpus])
            return f"{f'**{miss}**' if misses[answerer] == fewest else miss} ({unique[answerer]:,})"

        header = ("shortfall / all", [f"{counts[c][1]:,} / {counts[c][0]:,}" for c in corpora])
        print_rows(name, corpora, [header, *per_corpus(data, answerers, corpora, cell)])
        print()


# What the measured query time of each library covers (bench/TOOLS.md, Report).
TIME_SCOPE = """
Measured query time, not complete engine time. The table sums the fastest recorded time for each distinct query
both answerers answered. Each shared setup counts once at its fastest recorded time.
`-` indicates no answers or answers without times (`upstream`).
- musym: its reasoning calls and fact preparation. It builds and normalizes expressions while parsing, which is
  not timed.
- core: its reasoning calls and reasoner preparation.
- Halide: one selected call per query, or the step that decides a proof. The other calls that produce its answer and
  the fact encoding are not timed.
- PyTorch: one selected call per query. Building the `ShapeEnv` and other preparation are not timed. SymPy's caches
  persist between passes.
- TVM: one call per query. Excludes additional analyzer calls, fact encoding and `Analyzer` creation.
- z3: its solver calls and fact assertions, in `--jobs` parallel worker processes, by default one per two CPUs.

The Halide, PyTorch and TVM times are therefore lower bounds of their complete answerer cost.
"""

# What the full query time adds (bench/TOOLS.md, Report).
FULL_TIME_SCOPE = """
Full query time (`--timing full`) covers the same queries. `-` indicates an unavailable comparison.
Both tables measure the benchmark adapters. A compiler may reuse setup differently.
- musym and core: also parsing the query and its facts, which builds and normalizes their expressions.
- Halide: all calls used to compute the answer, and encoding the facts once per distinct fact list.
- PyTorch: all calls used to compute the answer, plus fact encoding and one `ShapeEnv` per distinct fact list across
  the corpus per pass. Creating symbols absent from the facts is excluded.
- TVM: all calls used to compute the answer. Each pass includes fact encoding and `Analyzer` creation once per
  distinct fact list in the corpus, and for `tvm-z3` once more for each proof that asks z3.
- z3: the same time as above.
"""


def timed(answers: list[Answer]) -> bool:
    """Whether an answerer recorded a time: `upstream` records none."""
    return any(answer.nanoseconds for answer in answers)


def print_time(data: Data, pairs: Pairs, answerers: list[str], corpora: list[str]) -> None:
    """Prints each answerer's measured query time against the baseline's, over the queries both answered.

    An answerer whose answers record no time, such as `upstream`, shows `-`, and so does every answerer compared with
    such a baseline.
    """
    baseline = answerers[0]

    def cell(corpus: str, answerer: str) -> str:
        if not (timed(data[corpus][baseline]) and timed(data[corpus][answerer])):
            return "-"
        time = pairs[corpus, baseline, answerer][1]
        seconds, baseline_seconds = time["other"] * 1e-9, time["baseline"] * 1e-9
        return f"{seconds:,.2f} / {baseline_seconds:,.2f} s, {speed(seconds, baseline_seconds)}"

    print_rows(f"measured query time, answerer / {baseline}", corpora, per_corpus(data, answerers[1:], corpora, cell))
    print(TIME_SCOPE)


def read_full_answers(out: pathlib.Path, corpus: str, answerer: str) -> list[Answer] | None:
    """Read full timings for this corpus and answerer, or return None if the file is absent.

    Raises CorpusMismatchError if query kinds or answer texts differ between the full and measured answer files.
    """
    path = full_path(out, corpus, answerer)
    if not path.exists():
        return None
    full, answers = read_answers(path), read_answers(answers_path(out, corpus, answerer, normalized=False))
    if [(a.kind, a.text) for a in full] != [(a.kind, a.text) for a in answers]:
        raise CorpusMismatchError(f"{path}: not the answers of {answers_path(out, corpus, answerer, normalized=False)}")
    return full


def full_pair_times(out: pathlib.Path, data: Data, corpora: list[str], baseline: str) -> dict[tuple[str, str], dict]:
    """Sum full times for each corpus and answerer pair over queries both answered.

    Only z3 uses its measured time for both modes. Skip pairs missing a required full timing file or measured time.
    """
    times = {}
    for corpus in corpora:
        full = {
            name: answers if name == "z3" else read_full_answers(out, corpus, name)
            for name, answers in data[corpus].items()
        }
        for answerer, answers in data[corpus].items():
            base = data[corpus][baseline]
            base_full, other_full = full[baseline], full[answerer]
            if answerer == baseline or base_full is None or other_full is None:
                continue
            if not (timed(base) and timed(answers)):
                continue
            both = answered_by_both(base, answers)
            times[corpus, answerer] = {
                "baseline": total_time(base_full, both),
                "other": total_time(other_full, both),
            }
    return times


def print_full_time(full: dict[tuple[str, str], dict], data: Data, answerers: list[str], corpora: list[str]) -> None:
    """Prints each answerer's full query time against the baseline's; nothing when no answerer has full times."""
    if not full:
        return

    def cell(corpus: str, answerer: str) -> str:
        if (corpus, answerer) not in full:
            return "-"
        seconds, baseline_seconds = full[corpus, answerer]["other"] * 1e-9, full[corpus, answerer]["baseline"] * 1e-9
        return f"{seconds:,.2f} / {baseline_seconds:,.2f} s, {speed(seconds, baseline_seconds)}"

    print_rows(f"full query time, answerer / {answerers[0]}", corpora, per_corpus(data, answerers[1:], corpora, cell))
    print(FULL_TIME_SCOPE)


def print_forms(data: Data, pairs: Pairs, answerers: list[str], corpora: list[str]) -> None:
    """Prints how many canonical forms equal the baseline's."""
    baseline = answerers[0]

    def cell(corpus: str, answerer: str) -> str:
        classes = pairs[corpus, baseline, answerer][0]
        forms = sum(n for name, n in classes.items() if name.startswith("canon form: "))
        equal = classes["canon form: equal"]
        exact = classes["canon form: differs, the baseline has an exact division"]
        percent = "-" if not forms else "100%" if equal == forms else f"{100 * equal / forms:.1f}%"
        return f"{percent} ({exact:,})"

    print_rows(f"canonical form equal to {baseline}'s", corpora, per_corpus(data, answerers[1:], corpora, cell))
    print(
        f"\nOver the `canon` queries both answered. In parentheses: the differing forms where {baseline} has an exact"
        " division and the answerer does not.\n"
    )


def print_unanswered(data: Data, pairs: Pairs, answerers: list[str], corpora: list[str]) -> None:
    """Prints how many queries each answerer leaves unanswered, and the conflicts between any two answerers."""

    def cell(corpus: str, answerer: str) -> str:
        answers = data[corpus][answerer]
        reasons = {"invalid": "!invalid", "not representable": "!unrepresentable"}
        counts = {name: sum(answer.text == text for answer in answers) for name, text in reasons.items()}
        notes = ", ".join(f"{n:,} {name}" for name, n in counts.items() if n)
        return f"{sum(not answer.answered for answer in answers):,}" + (f" ({notes})" if notes else "")

    print_rows("unanswered", corpora, per_corpus(data, answerers, corpora, cell))
    conflicts = [
        f"{corpus} {first}/{second} {n}"
        for (corpus, first, second), (classes, _time) in pairs.items()
        if (n := sum(count for name, count in classes.items() if "CONFLICT" in name or "DISJOINT" in name))
    ]
    print(f"\nConflicts between two answerers: {', '.join(conflicts) or 'none'}.\n")


def print_pairwise(data: Data, pairs: Pairs, corpora: list[str]) -> None:
    """Prints, per corpus and aspect, how many queries each answerer answers more strongly than each other one."""
    print("<details><summary>Pairwise: how many queries the row answers more strongly than the column</summary>\n")
    print("Over the queries both answered.\n")
    for corpus in corpora:
        names = list(data[corpus])
        for kind, name, stronger, weaker in ASPECTS:
            if not any(answer.kind == kind for answer in data[corpus][names[0]]):
                continue

            def count(
                first: str, second: str, corpus: str = corpus, stronger: str = stronger, weaker: str = weaker
            ) -> str:
                if first == second:
                    return "-"
                if (corpus, second, first) in pairs:
                    return f"{pairs[corpus, second, first][0][stronger]:,}"
                return f"{pairs[corpus, first, second][0][weaker]:,}"

            print_rows(
                f"{corpus}: {name}", names, [(first, [count(first, second) for second in names]) for first in names]
            )
            mixed = [
                f"{first}/{second} {classes[f'{kind}: {MIXED}']:,}"
                for (pair_corpus, first, second), (classes, _time) in pairs.items()
                if pair_corpus == corpus and classes[f"{kind}: {MIXED}"]
            ]
            if mixed:
                print(f"\nTighter at one end and looser at the other: {', '.join(mixed)}.")
            print()
    print("</details>")


def isolated_times(out: pathlib.Path, data: Data, corpora: list[str]) -> dict[str, dict[str, int]]:
    """Per corpus and musym answerer, the `total_time` with caches and isolated, over queries both runs answered."""
    times = {}
    for corpus in corpora:
        for answerer, answers in data[corpus].items():
            path = isolated_path(out, corpus, answerer)
            if not path.exists():
                continue
            isolated = read_answers(path)
            both = answered_by_both(answers, isolated)
            times[f"{corpus}/{answerer}"] = {
                "cached": total_time(answers, both),
                "isolated": total_time(isolated, both),
            }
    return times


def print_table(
    out: pathlib.Path, answerers: list[str], corpora: list[str], invalid: set[tuple[str, str, int]]
) -> None:
    """Prints the report of every answerer on every corpus.

    Writes the class counts against the first answerer, the measured and full times of each answerer that records
    them, and the times of each musym answerer with and without its caches, to summary.json. An answer in `invalid`
    counts as unanswered.
    """
    baseline = answerers[0]
    data: Data = {}
    for corpus in corpora:
        data[corpus] = {}
        for answerer in answerers:
            path = answers_path(out, corpus, answerer, normalized=True)
            if not path.exists():
                continue
            answers = read_answers(path)
            for index, answer in enumerate(answers):
                if (corpus, answerer, index + 1) in invalid:
                    answers[index] = Answer(answer.kind, answer.nanoseconds, "!invalid")
            data[corpus][answerer] = answers
        if baseline not in data[corpus]:
            raise MissingAnswersError(f"{corpus}: no answers of the baseline {baseline}")
    pairs: Pairs = {}
    for corpus in corpora:
        names = list(data[corpus])
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                pairs[corpus, first, second] = compare(data[corpus][first], data[corpus][second])
    full = full_pair_times(out, data, corpora, baseline)
    pairs_summary = {
        f"{corpus}/{answerer}": {"classes": dict(classes)}
        | ({"nanoseconds": time} if timed(data[corpus][baseline]) and timed(data[corpus][answerer]) else {})
        | ({"nanoseconds_full": full[corpus, answerer]} if (corpus, answerer) in full else {})
        for (corpus, first, answerer), (classes, time) in pairs.items()
        if first == baseline
    }
    summary = {"pairs": pairs_summary, "isolated": isolated_times(out, data, corpora)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(
        "Shortfall: the queries on which some answerer falls short of the best answer any answerer gave, out of all"
        " queries of the kind. Each cell is how many of them the answerer falls short on, and in parentheses how many"
        " only it answers best. An unanswered query falls short of a decided proof, a literal fold or a finite range"
        " end only. `-`: no answers to that corpus.\n"
    )
    print_shortfalls(data, answerers, corpora)
    print_time(data, pairs, answerers, corpora)
    print_full_time(full, data, answerers, corpora)
    print_forms(data, pairs, answerers, corpora)
    print_unanswered(data, pairs, answerers, corpora)
    print_pairwise(data, pairs, corpora)


def print_classes(baseline: pathlib.Path, other: pathlib.Path) -> None:
    """Prints every class count and the time of two normalized answer files of one corpus."""
    classes, time = compare(read_answers(baseline), read_answers(other))
    for name, n in sorted(classes.items()):
        print(f"{name:<60} {n:>7}")
    print(f"time, other / baseline: {time['other'] * 1e-9:.3f} / {time['baseline'] * 1e-9:.3f} s")
