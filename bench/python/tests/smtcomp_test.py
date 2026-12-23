# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests for SMT-COMP benchmark selection, execution, reporting, and translation checks."""

import gzip
import json
import pathlib
import sys

import pytest
from musym_bench import smtcomp


def file(logic: str, family: str, name: str) -> dict:
    return {"incremental": False, "logic": logic, "family": [family, "sub"], "name": name}


@pytest.fixture
def official(tmp_path: pathlib.Path) -> pathlib.Path:
    """Official data with three selected benchmarks and one benchmark of another logic."""
    benchmarks = [
        {"file": file("QF_LIA", "fam", "a.smt2"), "status": "unsat", "asserts": 1},
        {"file": file("QF_LIA", "fam", "b.smt2"), "status": "unknown", "asserts": 1},
        {"file": file("QF_IDL", "other", "c.smt2"), "status": "unknown", "asserts": 1},
        {"file": file("QF_BV", "bv", "d.smt2"), "status": "sat", "asserts": 1},
    ]
    results = [
        {"solver": s, "file": file("QF_LIA", "fam", "a.smt2"), "result": "unsat", "wallclock_time": t}
        for s, t in (("S1", 0.5), ("S2", 90.0))
    ]
    results += [
        {"solver": "S1", "file": file("QF_LIA", "fam", "b.smt2"), "result": "sat", "wallclock_time": 1.0},
        {"solver": "S2", "file": file("QF_LIA", "fam", "b.smt2"), "result": "Timeout", "wallclock_time": 1200.0},
        {"solver": "S1", "file": file("QF_IDL", "other", "c.smt2"), "result": "sat", "wallclock_time": 1.0},
        {"solver": "S2", "file": file("QF_IDL", "other", "c.smt2"), "result": "unsat", "wallclock_time": 1.0},
        {"solver": "S1", "file": file("QF_BV", "bv", "d.smt2"), "result": "sat", "wallclock_time": 1.0},
    ]
    with gzip.open(tmp_path / "benchmarks-2026.json.gz", "wt") as f:
        json.dump({"incremental": [], "non_incremental": benchmarks}, f)
    with gzip.open(tmp_path / "results-sq-2026.json.gz", "wt") as f:
        json.dump({"results": results}, f)
    return tmp_path


def test_selection_and_expected_answers(official: pathlib.Path) -> None:
    """Select benchmarks with official results and infer an unknown status only when the solver answers agree."""
    selection = smtcomp.load_selection(official, 2026, ["QF_LIA", "QF_IDL"])
    assert [b.path for b in selection] == [
        "non-incremental/QF_IDL/other/sub/c.smt2",
        "non-incremental/QF_LIA/fam/sub/a.smt2",
        "non-incremental/QF_LIA/fam/sub/b.smt2",
    ]
    rows: dict[str, dict[str, dict]] = {}
    for row in smtcomp.load_official_results(official, 2026, {"QF_LIA", "QF_IDL"}):
        rows.setdefault(smtcomp._file_key(row["file"]), {})[row["solver"]] = row
    expected = [smtcomp.expected_answer(b, rows) for b in selection]
    # The solvers disagree on c.smt2, so it has no expected answer.
    assert expected == [None, "unsat", "sat"]


@pytest.mark.parametrize(
    ("record", "expected", "outcome"),
    [
        (None, "unsat", "missing"),
        ({"answer": "unsat"}, "unsat", "correct-unsat"),
        ({"answer": "unsat"}, "sat", "wrong"),
        ({"answer": "sat"}, None, "unchecked"),
        ({"answer": "unknown"}, "unsat", "unknown"),
        ({"answer": "unknown", "errors": 2}, "unsat", "error"),
        ({"answer": "memout"}, "unsat", "memout"),
        ({"answer": "error"}, "unsat", "error"),
    ],
)
def test_classify(record: dict | None, expected: str | None, outcome: str) -> None:
    assert smtcomp.classify(record, expected) == outcome


def test_answer_keeps_the_benchmark_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """The record keeps the benchmark's logic when the script's `set-logic` names another."""
    monkeypatch.setattr(smtcomp, "run_limited", lambda *_: ('{"answer": "unknown", "logic": "QF_NIA"}\n', 0.1, 0.1, 0))
    bench = smtcomp.Benchmark("QF_LIA", "fam", "non-incremental/QF_LIA/fam/sub/a.smt2", "unsat")
    record = smtcomp.answer_one("musym-high", pathlib.Path("tool"), "z3", pathlib.Path(), bench, 1.0, 1 << 30)
    assert (record["logic"], record["answer"]) == ("QF_LIA", "unknown")


def test_fastest_official_time_counts_correct_competing_solvers() -> None:
    """A reference build's or a wrong answer's time is not the fastest official time."""
    bench = smtcomp.Benchmark("QF_LIA", "fam", "a.smt2", "unsat")
    official = {
        bench.path: {
            "S1": {"result": "unsat", "wallclock_time": 5.0},
            "S1-base": {"result": "unsat", "wallclock_time": 0.1},
            "S2": {"result": "sat", "wallclock_time": 0.01},
        }
    }
    records = {"musym-high": {bench.path: {"answer": "unsat", "wall_s": 1.0, "reason_s": 0.5}}}
    results = smtcomp.Results([bench], official, {bench.path: "unsat"}, records, ["QF_LIA"], 60.0)
    assert "| musym-high | 1 | 1.000 | 0.500 | 0.000 | 5.000 |" in smtcomp.time_section(results)


@pytest.mark.skipif(sys.platform != "linux", reason="run_limited sets resource limits that only Linux accepts")
def test_wall_clock_limit() -> None:
    """Stop a command that exceeds the wall-clock limit."""
    out, wall, _, code = smtcomp.run_limited([sys.executable, "-c", "import time; time.sleep(30)"], 0.5, 1 << 30)
    assert (out, code) == ("", -9)
    assert wall < 10


def test_run_resumes_after_partial_record(
    official: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On resume, discard the partial record and write a complete record after rerunning that benchmark."""
    out = tmp_path / "out"
    out.mkdir()
    a, b = "non-incremental/QF_LIA/fam/sub/a.smt2", "non-incremental/QF_LIA/fam/sub/b.smt2"
    (out / "musym-high.jsonl").write_text(json.dumps({"file": a, "answer": "unsat"}) + '\n{"file": "' + b[:10])
    ran = []

    def answer_one(_answerer: str, _tool: pathlib.Path, _z3: str, _root: pathlib.Path, bench, *_: object) -> dict:  # noqa: ANN001
        ran.append(bench.path)
        return {"file": bench.path, "answer": "unknown"}

    monkeypatch.setattr(smtcomp, "answer_one", answer_one)
    args = ["run", str(official), str(out), "--logics", "QF_LIA", "--answerers", "musym-high"]
    smtcomp.main([*args, "--tool", "tool", "--benchmarks", str(tmp_path), "--jobs", "1"])
    assert ran == [b]
    assert set(smtcomp.read_records(out, "musym-high")) == {a, b}


def test_report(official: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The report counts a correct unsat, a missed sat, and the official answers within each limit."""
    out = tmp_path / "out"
    out.mkdir()
    records = [
        {"file": "non-incremental/QF_LIA/fam/sub/a.smt2", "answer": "unsat", "wall_s": 0.1, "reason_s": 0.05},
        {"file": "non-incremental/QF_LIA/fam/sub/b.smt2", "answer": "unknown", "wall_s": 0.1},
    ]
    (out / "musym-high.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    smtcomp.main(["report", str(official), str(out), "--logics", "QF_LIA"])
    text = capsys.readouterr().out
    assert "| musym-high | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |" in text
    assert "| S1 | 2 | 1 | 1 | 2 | 1 | 1 | 2 | 1 | 1 |" in text
    assert "| S2 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |" in text
    assert "| musym-high* |  |  |  | 1 | 0 | 1 | 1 | 0 | 1 |" in text


def test_report_without_expected_answer(
    official: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Official answers on a benchmark without an expected answer count as solved, and one strategy gets one row."""
    out = tmp_path / "out"
    out.mkdir()
    record = {"file": "non-incremental/QF_IDL/other/sub/c.smt2", "answer": "unknown", "wall_s": 0.1}
    (out / "musym-high.jsonl").write_text(json.dumps(record) + "\n")
    smtcomp.main(["report", str(official), str(out), "--logics", "QF_IDL"])
    text = capsys.readouterr().out
    # S1 and S2 disagree on c.smt2, but both answers count because it has no expected answer.
    assert "| S1 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |" in text
    assert "| S2 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 |" in text
    assert text.count("| musym-high | QF_IDL |") == 1


@pytest.mark.parametrize(
    ("output", "verdict"),
    [
        ('{"answer": "memout"}\n', "memout"),
        ('fact\tv0 <= 0\n{"answer": "error", "reason": "text too long"}\n', "error"),
        ('{"answer": "unsupported", "reason": "quantifier"}\n', "unsupported"),
        ("fact\tv0 <= 0\n", "error"),
        ('fact\tv0 <= 0\nfact\t1 <= v0\n{"answer": "unknown", "queries": 0}\n', "unsat"),
        ('fact\tv0 <= 0\n{"answer": "unknown", "queries": 0}\n', "sat"),
    ],
)
def test_translated_verdict(monkeypatch: pytest.MonkeyPatch, output: str, verdict: str) -> None:
    """Pass only complete translations to Z3. A memory limit or error can leave partial facts."""
    monkeypatch.setattr(smtcomp, "run_limited", lambda *_: (output, 0.0, 0.0, 0))
    assert smtcomp.translated_verdict(pathlib.Path("tool"), pathlib.Path("script"), 1.0) == verdict
