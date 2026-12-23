# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Compare answer strength, call time and full time on the ported corpora (README.md, Strength and cost)."""

import math
import pathlib
from collections import Counter

from musym_bench import report
from musym_bench.answers import Answer, total_time
from musym_bench.ports import PORTS
from musym_bench.runner import UPSTREAM
from musym_bench.table import falls_short, is_decisive

PARTICIPANTS = ["musym-low", "musym-medium", "musym-high", "halide", "torch", "tvm", "tvm-z3", "z3"]
REFERENCE = "musym-high"
TIMINGS = ("call", "full")
# Stands in for an unvalidated claim when answers are compared. Answer.answered treats it as a missing answer.
UNCOUNTED = "!unsupported"


def source_project(corpus: str) -> str:
    """Corpora ported from the same repository share one weight."""
    return PORTS[corpus].provenance.repository


def is_unvalidated_claim(row: dict) -> bool:
    """Invalid claims already carry the !invalid marker and count separately."""
    return is_decisive(row["call"]) and not any(check["verdict"] == "valid" for check in row["verdicts"])


def require_verdicts(corpus: dict) -> None:
    """Reject informative claims the referee never checked, which would otherwise count as inconclusive."""
    for engine, rows in corpus["answers"].items():
        if unchecked := sum(is_decisive(row["call"]) and not row["verdicts"] for row in rows):
            raise ValueError(f"{corpus['name']}/{engine}: {unchecked:,} claims have no referee verdict")


def strengths(corpus: dict, participants: list[str]) -> tuple[dict[str, int], int, dict[str, dict[str, int]]]:
    """Count best-known answers, informative queries, and invalid and unvalidated claims.

    Include upstream claims when determining the best answer, but score only the participants.
    """
    queries, rows = corpus["queries"], corpus["answers"]
    engines = [engine for engine in rows if engine in participants or engine == UPSTREAM]
    answers = {
        engine: [
            Answer(row["call"].kind, 0, UNCOUNTED) if is_unvalidated_claim(row) else row["call"] for row in rows[engine]
        ]
        for engine in engines
    }
    best = dict.fromkeys(participants, 0)
    informative = 0
    for index, query in enumerate(queries):
        group = [answers[engine][index] for engine in engines]
        if any(is_decisive(answer) for answer in group):
            informative += 1
            for engine, short in zip(engines, falls_short(query["kind"], group), strict=True):
                if engine in best and not short:
                    best[engine] += 1
    counts = {
        engine: {
            "invalid": sum(row["call"].text == "!invalid" for row in rows[engine]),
            "unvalidated": sum(is_unvalidated_claim(row) for row in rows[engine]),
        }
        for engine in participants
    }
    return best, informative, counts


def time_ratios(corpus: dict, participants: list[str]) -> dict[str, dict[str, float]]:
    """Divide each total by the corresponding reference time. Include every query, even failed attempts."""
    every_query = list(range(len(corpus["queries"])))
    totals = {}
    for engine in participants:
        if set(TIMINGS) - set(corpus["timings"][engine]):
            raise ValueError(f"{corpus['name']}/{engine}: missing call or full times")
        rows = corpus["answers"][engine]
        totals[engine] = {mode: total_time([row[mode] for row in rows], every_query) for mode in TIMINGS}
    if any(totals[REFERENCE][timing] == 0 for timing in TIMINGS):
        raise ValueError(f"{corpus['name']}: {REFERENCE} has zero total call or full time")
    return {
        engine: {timing: totals[engine][timing] / totals[REFERENCE][timing] for timing in TIMINGS}
        for engine in participants
    }


def corpus_point(corpus: dict, participants: list[str]) -> dict:
    """Score each participant on one corpus."""
    name = corpus["name"]
    if missing := [engine for engine in participants if engine not in corpus["answers"]]:
        raise ValueError(f"{name}: missing answers from {', '.join(missing)}")
    best, informative, counts = strengths(corpus, participants)
    if not informative:
        raise ValueError(f"{name}: no informative queries")
    ratios = time_ratios(corpus, participants)
    return {
        "queries": len(corpus["queries"]),
        "informative": informative,
        "engines": {
            engine: {
                "best": best[engine],
                "strength": best[engine] / informative,
                "time": ratios[engine],
                "counts": counts[engine],
            }
            for engine in participants
        },
    }


def combined_point(points: dict[str, dict]) -> dict[str, dict]:
    """Give each project equal weight and divide its weight equally among its corpora.

    Average strength arithmetically and each time ratio geometrically. Sum counts without weights.
    """
    sizes = Counter(source_project(corpus) for corpus in points)
    weights = {corpus: 1 / len(sizes) / sizes[source_project(corpus)] for corpus in points}
    result = {}
    for engine in next(iter(points.values()))["engines"]:
        values = [(weight, points[corpus]["engines"][engine]) for corpus, weight in weights.items()]
        if any(value["time"][timing] <= 0 for _, value in values for timing in TIMINGS):
            raise ValueError(f"{engine}: geometric averaging requires positive time ratios")
        result[engine] = {
            "strength": sum(weight * value["strength"] for weight, value in values),
            "time": {
                t: math.exp(sum(weight * math.log(value["time"][t]) for weight, value in values)) for t in TIMINGS
            },
            "counts": {key: sum(value["counts"][key] for _, value in values) for key in values[0][1]["counts"]},
        }
    return result


def dominated_by(points: dict[str, dict], invalid_answerers: set[str]) -> dict[str, list[str]]:
    """List answerers that match or beat each participant on all three measures and improve on at least one.

    An answerer with an invalid claim cannot dominate another.
    """

    def dominates(a: dict, b: dict) -> bool:
        better = a["strength"] > b["strength"] or any(a["time"][t] < b["time"][t] for t in TIMINGS)
        return better and a["strength"] >= b["strength"] and all(a["time"][t] <= b["time"][t] for t in TIMINGS)

    return {
        engine: [
            other for other in points if other not in invalid_answerers and dominates(points[other], points[engine])
        ]
        for engine in points
    }


def analyse(out: pathlib.Path, corpora: list[str], verdicts: list[pathlib.Path]) -> dict:
    """Compare strength and timing for each selected corpus and for all of them combined."""
    loaded = {name: report.load_corpus(out, name, [*PARTICIPANTS, UPSTREAM], set()) for name in corpora}
    # require_verdicts catches missing verdicts, so the files of corpora outside the selection do no harm.
    report.attach_verdicts(loaded, verdicts, allow_unrelated=True)
    for name, corpus in loaded.items():
        # Without them, queries that only upstream decides would drop out of the total.
        if UPSTREAM not in corpus["answers"]:
            raise ValueError(f"{name}: missing answers from {UPSTREAM}")
        require_verdicts(corpus)
    points = {name: corpus_point(corpus, PARTICIPANTS) for name, corpus in loaded.items()}
    combined: dict = {"engines": combined_point(points)}
    for point in [*points.values(), combined]:
        point["invalid_answerers"] = [
            engine for engine, values in point["engines"].items() if values["counts"]["invalid"]
        ]
        point["dominated_by"] = dominated_by(point["engines"], set(point["invalid_answerers"]))
    return {"participants": PARTICIPANTS, "reference": REFERENCE, "corpora": points, "combined": combined}


def markdown(data: dict) -> str:
    """Format one table for the combined corpora, then the query counts and frontier of each corpus."""
    combined, reference = data["combined"], data["reference"]
    lines = [
        f"| answerer | strength | call / {reference} | full / {reference} | dominated by | invalid | unvalidated |",
        "|---|---|---|---|---|---|---|",
    ]
    for engine, point in combined["engines"].items():
        dominators = ", ".join(combined["dominated_by"][engine]) or "-"
        if engine in combined["invalid_answerers"]:
            dominators += " (excluded from Pareto frontier due to invalid claims)"
        time, claims = point["time"], point["counts"]
        lines.append(
            f"| {engine} | {point['strength']:.1%} | {time['call']:.3g} | {time['full']:.3g} | {dominators} "
            f"| {claims['invalid']:,} | {claims['unvalidated']:,} |"
        )
    lines.append("")
    for corpus, point in data["corpora"].items():
        frontier = [
            engine
            for engine, by in point["dominated_by"].items()
            if not by and engine not in point["invalid_answerers"]
        ]
        lines.append(
            f"{corpus}: {point['queries']:,} queries, {point['informative']:,} informative, "
            f"frontier: {', '.join(frontier)}"
        )
    return "\n".join(lines)
