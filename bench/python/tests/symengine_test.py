# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the SymEngine comparison: the plan, the runs, the classification of results, the crosscheck and the report."""

import json
import pathlib
import subprocess

import pytest
from musym_bench import symengine


def record(engine: str, summands: int = 3, values: list | None = None, **extra: object) -> dict:
    values = [["6"], ["-1"], ["40"]] if values is None else values
    return {"engine": engine, "ns": 1000, "summands": summands, "maxrss_kb": 4000, "values": values, **extra}


def report(tmp_path: pathlib.Path, runs: list[dict], capsys: pytest.CaptureFixture[str]) -> str:
    """The report of `runs`."""
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    capsys.readouterr()
    symengine.main(["report", "--out", str(tmp_path)])
    return capsys.readouterr().out


def test_plan_runs_every_benchmark_at_its_upstream_size_first() -> None:
    plan = symengine.plan()
    assert plan[: len(symengine.UPSTREAM)] == [(name, size) for name, (_, size) in symengine.UPSTREAM.items()]
    assert ("expand1", 4) in plan


def test_equal_fingerprints_are_the_same_result() -> None:
    records = {e: record(e) for e in symengine.ENGINES}
    assert symengine.classify(records) == ("same", {"musym", "musym-core"})


def test_fewer_summands_with_equal_values_keep_a_product() -> None:
    records = {
        "symengine": record("symengine", summands=56),
        "musym": record("musym", 1),
        "musym-core": record("musym-core", 1),
    }
    assert symengine.classify(records)[0] == "musym keeps a product (1 vs 56 summands)"


def test_more_summands_are_not_a_kept_product() -> None:
    records = {
        "symengine": record("symengine", summands=3, intermediate_summands=55),
        "musym": record("musym", summands=5, intermediate_summands=55),
    }
    assert symengine.classify(records)[0] == "musym has more summands (5 vs 3 summands)"
    records["musym"] = record("musym", summands=3, intermediate_summands=60)
    assert symengine.classify(records)[0] == "musym expands into more summands (60 vs 55 intermediate summands)"


def test_a_value_only_one_engine_evaluates_is_not_compared() -> None:
    records = {
        "symengine": record("symengine", values=[["1" * 30], ["1"], ["2"]]),
        "musym": record("musym", values=[[None], ["1"], ["2"]]),
    }
    assert symengine.classify(records)[0] == "same (1 of 3 values unchecked)"


def test_an_unexpanded_intermediate_is_not_the_same_work() -> None:
    records = {
        "symengine": record("symengine", summands=1, intermediate_summands=5050),
        "musym": record("musym", summands=1, intermediate_summands=1),
    }
    assert symengine.classify(records)[0] == "musym skips an expansion (1 vs 5050 intermediate summands)"


@pytest.mark.parametrize(
    ("musym", "expected"),
    [
        (record("musym", values=[["7"], ["-1"], ["40"]]), "VALUE MISMATCH (musym)"),
        (record("musym", count=10), "COUNT MISMATCH (musym)"),
        (record("musym", values=[["6"], ["-1"]]), "FINGERPRINT MISMATCH (musym)"),
        (record("musym", intermediate_summands=3), "FINGERPRINT MISMATCH (musym)"),
        ({"engine": "musym", "error": "the power overflows"}, "musym: the power overflows"),
    ],
)
def test_wrong_or_failed_musym_results_are_reported(musym: dict, expected: str) -> None:
    assert symengine.classify({"symengine": record("symengine"), "musym": musym})[0] == expected


def test_a_core_failure_is_reported_as_an_error() -> None:
    """musym-suite core reports a null result as an error, as the public API reports its exception."""
    records = {
        "symengine": record("symengine"),
        "musym": record("musym"),
        "musym-core": {"engine": "musym-core", "error": "a construction failed"},
    }
    assert symengine.classify(records) == ("musym same; musym-core: a construction failed", {"musym"})


def test_a_verdict_of_one_engine_names_both() -> None:
    """A verdict of the public API alone does not read like the verdict of both engines."""
    records = {
        "symengine": record("symengine", summands=56),
        "musym": record("musym", summands=1),
        "musym-core": record("musym-core", summands=56),
    }
    assert symengine.classify(records) == ("musym keeps a product (1 vs 56 summands); musym-core same", {"musym-core"})


def test_a_wrong_result_leaves_the_other_engine_same() -> None:
    records = {
        "symengine": record("symengine"),
        "musym": record("musym"),
        "musym-core": record("musym-core", values=[["7"], ["-1"], ["40"]]),
    }
    assert symengine.classify(records) == ("VALUE MISMATCH (musym-core)", {"musym"})


def test_a_benchmark_without_musym_runs_is_symengine_only() -> None:
    assert symengine.classify({"symengine": record("symengine")})[0] == "SymEngine only"


def test_report_prints_upstream_sizes_and_sweeps(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = [
        {**record(engine, first_ns=500, iterations=10000), "benchmark": "matrix_add1", "size": 10000, "repetition": r}
        for engine in symengine.ENGINES
        for r in range(3)
    ]
    runs += [{**record(engine), "benchmark": "expand1", "size": 4, "repetition": 0} for engine in symengine.ENGINES]
    runs += [
        {**record(engine, first_ns=300, iterations=10000), "benchmark": "R7int", "size": 10000, "repetition": 0}
        for engine in symengine.ENGINES
    ]
    runs += [{**record(engine), "benchmark": "R2", "size": 15, "repetition": 0} for engine in symengine.ENGINES]
    out = report(tmp_path, runs, capsys)
    assert "| matrix_add1 | 10000 | 1.0 µs [1.0 µs-1.0 µs]<br>0 ns/it |" in out
    assert "| expand1 | 4 |" in out.split("## Sweeps")[1]
    first_iterations = out.split("## Repeated operations")[1]
    assert "| matrix_add1 | 500 ns | 0 ns |" in first_iterations
    assert "| R7int | 300 ns | 0 ns |" in first_iterations
    assert "| R2 |" not in first_iterations


def test_report_prints_no_ratio_for_different_results(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = [
        {**record("symengine", summands=56), "benchmark": "expand1", "size": 5, "repetition": 0},
        {**record("musym", summands=1), "benchmark": "expand1", "size": 5, "repetition": 0},
    ]
    row = next(line for line in report(tmp_path, runs, capsys).splitlines() if line.startswith("| expand1 | 5 |"))
    assert row.split(" | ")[5:7] == ["—", "—"]


def test_report_prints_the_ratio_of_an_engine_with_the_same_result(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An engine that computed SymEngine's result in every run gets its ratio, whatever the other engine's verdict."""
    runs = [
        {**record("symengine", summands=56), "benchmark": "expand1", "size": 5, "repetition": r} for r in (0, 1)
    ] + [{**record("musym", summands=56, ns=500), "benchmark": "expand1", "size": 5, "repetition": r} for r in (0, 1)]
    runs += [{**record("musym-core", summands=1), "benchmark": "expand1", "size": 5, "repetition": 0}]
    runs += [{**record("musym-core", summands=56), "benchmark": "expand1", "size": 5, "repetition": 1}]
    row = next(line for line in report(tmp_path, runs, capsys).splitlines() if line.startswith("| expand1 | 5 |"))
    assert row.split(" | ")[5:7] == ["0.50", "—"]
    assert "differs between runs" in row


def test_report_counts_the_runs_with_a_time(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An engine that fails every run of one row leaves the count to the runs that have a time."""
    engines = ("symengine", "musym")
    runs = [{**record(e), "benchmark": "R2", "size": 15, "repetition": r} for e in engines for r in (0, 1)]
    runs += [{"engine": "musym", "benchmark": "R3", "size": 10, "repetition": r, "error": "timeout"} for r in (0, 1)]
    runs += [{**record("symengine"), "benchmark": "R3", "size": 10, "repetition": r} for r in (0, 1)]
    assert "Median [min-max] of 2 runs" in report(tmp_path, runs, capsys)


def test_programs_bind_symbols_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lazy binding would resolve each function of libmusym.so on its first call, inside the timer."""
    envs = []

    def run(*_: object, env: dict[str, str], **__: object) -> subprocess.CompletedProcess:
        envs.append(env)
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    monkeypatch.setattr(symengine.subprocess, "run", run)
    symengine._run(["musym-suite", "public", "R3"], 60.0)
    assert envs[0]["LD_BIND_NOW"] == "1"


def test_output_that_is_not_a_record_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    done = subprocess.CompletedProcess([], -9, stdout='{"benchmark": "add1", "ns": 12', stderr="")
    monkeypatch.setattr(symengine.subprocess, "run", lambda *_, **__: done)
    record = symengine._run_one(["musym-suite", "public"], "add1", 3000, 60.0, None)
    assert record == {"error": 'unparsable output: {"benchmark": "add1", "ns": 12'}


def test_a_crash_after_the_record_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A record without an error from a process that failed comes from a crash; a driver's own error record stays."""
    printed = json.dumps({**record("musym"), "benchmark": "add1", "size": 3000})
    done = subprocess.CompletedProcess([], -11, stdout=printed + "\n", stderr="Segmentation fault")
    monkeypatch.setattr(symengine.subprocess, "run", lambda *_, **__: done)
    crashed = symengine._run_one(["musym-suite", "public"], "add1", 3000, 60.0, None)
    assert crashed == {"error": "exit -11: Segmentation fault after printing its record"}
    failed = {"engine": "musym", "benchmark": "add1", "size": 3000, "error": "a construction failed"}
    reported = subprocess.CompletedProcess([], 1, stdout=json.dumps(failed) + "\n", stderr="")
    monkeypatch.setattr(symengine.subprocess, "run", lambda *_, **__: reported)
    assert symengine._run_one(["musym-suite", "core"], "add1", 3000, 60.0, None) == failed


def test_commands_keep_earlier_records(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """A second crosscheck into one directory stops instead of replacing the first one's records."""
    done = subprocess.CompletedProcess([], 0, stdout="12ms\n", stderr="")
    monkeypatch.setattr(symengine.subprocess, "run", lambda *_, **__: done)
    crosscheck = ["crosscheck", "--upstream", "bench", "--out", str(tmp_path / "out"), "--runs", "1"]
    symengine.main(crosscheck)
    recorded = (tmp_path / "out" / "upstream.jsonl").read_text()
    with pytest.raises(SystemExit, match=r"upstream\.jsonl exists"):
        symengine.main(crosscheck)
    assert (tmp_path / "out" / "upstream.jsonl").read_text() == recorded


def test_report_lists_each_verdict_when_runs_differ(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A wrong result in one run, or a run that failed, shows in the row, and the row gets no ratio."""
    runs = [
        {**record(e), "benchmark": "R2", "size": 15, "repetition": r} for e in ("symengine", "musym") for r in (0, 1)
    ]
    runs += [{**record("symengine"), "benchmark": "R3", "size": 10, "repetition": r} for r in (0, 1, 2)]
    runs += [{**record("musym"), "benchmark": "R3", "size": 10, "repetition": r} for r in (0, 1)]
    runs[1]["values"] = [["7"], ["-1"], ["40"]]
    runs.append({"engine": "musym", "benchmark": "R3", "size": 10, "repetition": 2, "error": "timeout after 600 s"})
    rows = {line.split(" | ")[0][2:]: line.split(" | ") for line in report(tmp_path, runs, capsys).splitlines()[:20]}
    assert rows["R2"][-1] == "differs between runs: same (1 of 2); VALUE MISMATCH (musym) (1 of 2) |"
    assert rows["R3"][-1] == "differs between runs: same (2 of 3); musym: timeout after 600 s (1 of 3) |"
    assert rows["R2"][5:7] == rows["R3"][5:7] == ["—", "—"]


def test_crosscheck_reads_each_program_time_and_records_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each program's pattern and unit, a pinned CPU, and a failed or silent program in the report."""
    printed = {
        "add1": "123ms\n",
        "expand1": "Expanding\n45ms\n",
        "matrix_add1": "7 microseconds\n",
        "matrix_add2": "0 microseconds\n",
        "symbench": "Time for R2 : \t     0.500000000\nTime for R3 : \t     0.001000000\n",
    }
    commands = []

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        program = pathlib.Path(command[-1]).name
        if program == "expand6":
            raise subprocess.TimeoutExpired(command, 600)
        if program == "expand2":
            return subprocess.CompletedProcess(command, 1, stdout="7ms\n", stderr="boom")
        return subprocess.CompletedProcess(command, 0, stdout=printed.get(program, ""), stderr="")

    monkeypatch.setattr(symengine.subprocess, "run", run)
    symengine.main(["crosscheck", "--upstream", "bench", "--out", str(tmp_path), "--runs", "1", "--cpu", "3"])
    assert all(command[:3] == ["taskset", "-c", "3"] for command in commands)
    upstream = {r["benchmark"]: r for r in map(json.loads, (tmp_path / "upstream.jsonl").read_text().splitlines())}
    assert upstream["expand2"] == {
        "program": "expand2",
        "benchmark": "expand2",
        "repetition": 0,
        "ns": None,
        "error": "exit 1: boom",
    }
    assert upstream["expand6"]["error"] == "timeout after 600 s"
    runs = [
        {**record("symengine"), "benchmark": "add1", "size": 3000, "ns": 135.3e6, "repetition": 0},
        {**record("symengine"), "benchmark": "matrix_add2", "size": 10000, "ns": 15e6, "repetition": 0},
    ]
    out = report(tmp_path, runs, capsys).split("## SymEngine's own programs")[1]
    # Whole milliseconds or microseconds per iteration are truncated: 123ms is 123 to 124 ms.
    assert "| add1 | add1.cpp | 123.00 ms-124.00 ms | 135.30 ms | 1.09-1.10 | 0 |" in out
    assert "| expand1 | expand1.cpp | 45.00 ms-46.00 ms | — | — | 0 |" in out
    assert "| expand2 | expand2.cpp | — | — | — | 1 |" in out
    assert "| expand6 | expand6.cpp | — | — | — | 1 |" in out
    assert "| matrix_add1 | matrix_add1.cpp | 70.00 ms-80.00 ms | — | — | 0 |" in out
    assert "| matrix_add2 | matrix_add2.cpp | < 10.00 ms | 15.00 ms | > 1.50 | 0 |" in out
    assert "| R2 | symbench.cpp | 500.00 ms | — | — | 0 |" in out
    assert "| R3 | symbench.cpp | 1.00 ms | — | — | 0 |" in out
    assert "| S1 | symbench.cpp | — | — | — | 1 |" in out
