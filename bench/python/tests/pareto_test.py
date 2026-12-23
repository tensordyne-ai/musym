# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test answer strength, time ratios, project weights and Pareto dominance."""

import hashlib
import json
import pathlib
import subprocess
import sys

import pytest
from musym_bench import pareto
from musym_bench.answers import Answer, Setup
from musym_bench.runner import FULL_TIMED, UPSTREAM


def corpus(kinds: list[str], answers: dict[str, list]) -> dict:
    """Build the subset of a loaded report corpus used by Pareto comparisons.

    Each answer is "text" or "text:verdict", or a tuple of that, its call and full times and their setups.
    """

    def row(kind: str, answer: str | tuple) -> dict:
        claim, ns, full_ns, setups, full_setups = (answer, 0, 0, [], []) if isinstance(answer, str) else answer
        text, _, verdict = claim.partition(":")
        verdicts = [{"verdict": verdict}] if verdict else []
        return {
            "call": Answer(kind, ns, text, tuple(Setup(*setup) for setup in setups)),
            "full": Answer(kind, full_ns, text, tuple(Setup(*setup) for setup in full_setups)),
            "verdicts": verdicts,
        }

    return {
        "name": "jax-tests",
        "queries": [{"line": line, "kind": kind} for line, kind in enumerate(kinds, 1)],
        "timings": {engine: ["call", "full"] for engine in answers},
        "answers": {
            engine: [row(kind, answer) for kind, answer in zip(kinds, rows, strict=True)]
            for engine, rows in answers.items()
        },
    }


def test_strength_counts_validated_best_known_answers_among_informative_queries() -> None:
    """Only validated claims make a query informative. A validated upstream claim can set the best result."""
    loaded = corpus(
        ["prove"] * 5 + ["range"],
        {
            "musym-high": [
                "True:valid",
                "Indeterminate",
                "True:unknown",
                "!invalid:invalid",
                "Indeterminate",
                "0,10:valid",
            ],
            "z3": ["Indeterminate", "Indeterminate", "True:valid", "Indeterminate", "Indeterminate", "0,12:valid"],
            "upstream": ["Indeterminate"] * 4 + ["True:valid", "!unsupported"],
        },
    )
    best, informative, counts = pareto.strengths(loaded, ["musym-high", "z3"])
    assert (best, informative) == ({"musym-high": 2, "z3": 1}, 4)
    assert counts["musym-high"] == {"invalid": 1, "unvalidated": 1}
    assert counts["z3"] == {"invalid": 0, "unvalidated": 0}


def timed_corpus() -> dict:
    """Line 1 includes shared setup for musym-high. tvm skips it. Both record zero time for line 3."""
    return corpus(
        ["prove"] * 3,
        {
            "musym-high": [
                ("True:valid", ns, ns + 100, [("prepare", 1, 5)], [("parse", 1, 50), ("prepare", 1, 5)])
                for ns in (10, 20)
            ]
            + ["True:valid"],
            "tvm": ["!unsupported", ("True:valid", 30, 60, [], []), "True:valid"],
            "z3": [("True:valid", ns, ns, [], []) for ns in (4000, 2000, 3000)],
        },
    )


def test_time_covers_every_query_and_counts_each_setup_once() -> None:
    """Include failed attempts and count the setup that several queries share once."""
    point = pareto.corpus_point(timed_corpus(), ["musym-high", "tvm", "z3"])
    assert (point["queries"], point["informative"]) == (3, 3)
    engines = point["engines"]
    assert engines["tvm"]["time"] == {"call": 30 / 30, "full": 60 / 230}
    assert engines["z3"]["time"] == {"call": 9000 / 30, "full": 9000 / 230}
    assert engines["musym-high"]["time"] == {"call": 1, "full": 1}
    loaded = timed_corpus()
    loaded["timings"]["tvm"] = ["call"]
    with pytest.raises(ValueError, match="tvm: missing call or full times"):
        pareto.corpus_point(loaded, ["musym-high", "tvm", "z3"])


def prove_corpus(high: list[tuple], z3: list[tuple]) -> dict:
    """Use each (claim, ns) pair for both call and full time."""
    answers = {"musym-high": high, "z3": z3}
    return corpus(
        ["prove"] * len(high), {e: [(claim, ns, ns, [], []) for claim, ns in rows] for e, rows in answers.items()}
    )


def test_time_includes_queries_only_one_engine_answers() -> None:
    """Only z3 answers line 2. That makes z3 stronger and slower, so neither engine dominates."""
    loaded = prove_corpus([("True:valid", 10), ("!unsupported", 0)], [("True:valid", 1), ("True:valid", 10_000)])
    engines = pareto.corpus_point(loaded, ["musym-high", "z3"])["engines"]
    assert (engines["musym-high"]["strength"], engines["z3"]["strength"]) == (0.5, 1.0)
    assert engines["z3"]["time"]["call"] == 10_001 / 10
    assert pareto.dominated_by(engines, set()) == {"musym-high": [], "z3": []}


def test_zero_reference_time_raises_an_error() -> None:
    with pytest.raises(ValueError, match="musym-high has zero total"):
        pareto.corpus_point(prove_corpus([("True:valid", 0)], [("True:valid", 5)]), ["musym-high", "z3"])


def test_combined_point_weights_each_project_equally() -> None:
    """The two Halide corpora share one project weight. Counts add without weighting."""

    def point(strength: float, call: float) -> dict:
        return {"engines": {"x": {"strength": strength, "time": {"call": call, "full": 2.0}, "counts": {"invalid": 1}}}}

    points = {"halide-tests": point(0.2, 1.0), "halide-rules": point(0.6, 4.0), "xla-tests": point(1.0, 16.0)}
    result = pareto.combined_point(points)["x"]
    assert result["strength"] == pytest.approx(0.25 * 0.2 + 0.25 * 0.6 + 0.5 * 1.0)
    assert result["time"]["call"] == pytest.approx(2**2.5)
    assert (result["time"]["full"], result["counts"]) == (pytest.approx(2.0), {"invalid": 3})
    points["xla-tests"]["engines"]["x"]["time"]["call"] = 0
    with pytest.raises(ValueError, match="requires positive time ratios"):
        pareto.combined_point(points)


def test_dominance_checks_both_timings_and_excludes_ties_and_engines_with_invalid_claims() -> None:
    def point(strength: float, call: float, full: float) -> dict:
        return {"strength": strength, "time": {"call": call, "full": full}}

    points = {
        "a": point(0.9, 1, 1),
        "b": point(0.8, 2, 2),
        "c": point(0.95, 10, 10),
        "d": point(0.9, 1, 1),
        "e": point(0.9, 0.5, 3),
    }
    assert pareto.dominated_by(points, set()) == {"a": [], "b": ["a", "d"], "c": [], "d": [], "e": []}
    assert pareto.dominated_by(points, {"a"})["b"] == ["d"]


def write_run(out: pathlib.Path) -> pathlib.Path:
    """Write one corpus with both timings and a verdict for each participant and upstream on line 1."""
    tsv = out / "jax-tests.tsv"
    tsv.write_text("prove\t1\tx <= x\t\nprove\t1\tx < y\t\n")
    engines = [*pareto.PARTICIPANTS, UPSTREAM]
    for slot, engine in enumerate(engines, 1):
        rows = f"1\tprove\t{slot * 10}\tTrue\n2\tprove\t{slot * 10}\tIndeterminate\n"
        for suffix in ("answers", "normalized", *(("full.answers",) if engine in FULL_TIMED else ())):
            (out / f"jax-tests.{engine}.{suffix}").write_text(f"# {engine}\n{rows}")
    sha256 = hashlib.sha256(tsv.read_bytes()).hexdigest()
    record = {"corpus": "jax-tests", "corpus_sha256": sha256, "line": 1, "kind": "prove", "answer": "True"}
    record |= {"verdict": "valid", "rlimit": 1000, "comparison": "other: prove: agree"}
    verdicts = out / "verdicts.jsonl"
    verdicts.write_text("".join(json.dumps(record | {"answerer": engine}) + "\n" for engine in engines))
    return verdicts


def test_command_reports_strength_and_time_in_markdown_and_json(tmp_path: pathlib.Path) -> None:
    """Flag invalid claims in the table and name any missing answerer in the error."""
    verdicts = write_run(tmp_path)

    def pareto_command(*options: str) -> subprocess.CompletedProcess:
        command = [sys.executable, "-m", "musym_bench", "pareto", str(tmp_path), "--corpora", "jax-tests"]
        arguments = [*command, "--verdicts", str(verdicts), *options]
        return subprocess.run(arguments, capture_output=True, text=True, check=False)  # noqa: S603  # this package's command line

    result = pareto_command("--json", str(tmp_path / "points.json"))
    assert result.returncode == 0, result.stderr
    assert "jax-tests: 2 queries, 1 informative, frontier: musym-low" in result.stdout
    data = json.loads((tmp_path / "points.json").read_text())
    assert data["combined"]["engines"]["z3"]["time"]["call"] == pytest.approx(80 / 30)
    assert data["corpora"]["jax-tests"]["engines"]["torch"]["strength"] == 1.0
    records = [json.loads(row) for row in verdicts.read_text().splitlines()]
    refuted = [row | {"verdict": "invalid"} if row["answerer"] == "torch" else row for row in records]
    verdicts.write_text("".join(json.dumps(row) + "\n" for row in refuted))
    result = pareto_command()
    assert "| torch | 0.0% |" in result.stdout
    assert "excluded from Pareto frontier due to invalid claims" in result.stdout
    verdicts.write_text("".join(json.dumps(row) + "\n" for row in records if row["answerer"] != "torch"))
    result = pareto_command()
    assert result.returncode != 0
    assert "jax-tests/torch: 1 claims have no referee verdict" in result.stderr
    # A verdict file of a corpus outside the selection is ignored.
    verdicts.write_text("".join(json.dumps(row) + "\n" for row in records))
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(records[0] | {"corpus": "xla-tests"}) + "\n")
    assert pareto_command("--verdicts", str(other)).returncode == 0
    (tmp_path / "jax-tests.upstream.normalized").rename(tmp_path / "upstream.normalized")
    (tmp_path / "jax-tests.upstream.answers").rename(tmp_path / "upstream.answers")
    result = pareto_command()
    assert result.returncode != 0
    assert "jax-tests: missing answers from upstream" in result.stderr
    (tmp_path / "upstream.normalized").rename(tmp_path / "jax-tests.upstream.normalized")
    (tmp_path / "upstream.answers").rename(tmp_path / "jax-tests.upstream.answers")
    for suffix in ("answers", "normalized", "full.answers"):
        (tmp_path / f"jax-tests.torch.{suffix}").unlink()
    result = pareto_command()
    assert result.returncode != 0
    assert "jax-tests: missing answers from torch" in result.stderr
    assert "Traceback" not in result.stderr
