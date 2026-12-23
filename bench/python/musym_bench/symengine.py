# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Runs SymEngine's benchmark workloads with SymEngine and musym and reports the comparison (bench/symengine/README.md).

`run` measures each benchmark and size once per engine per repetition. It interleaves engines, starts each run in
a fresh process, and writes one JSON record per run to `OUT/runs.jsonl`. `crosscheck` runs SymEngine's
unmodified benchmark programs and writes the times they print to `OUT/upstream.jsonl`. `report` prints a Markdown
report of both.
"""

# ruff: noqa: T201  # a command-line tool that prints its report

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import TextIO

ENGINES = ("symengine", "musym", "musym-core")

# The upstream program of each benchmark and its upstream size: an exponent, a count of terms or symbols, or a count of
# repetitions in the timed region.
UPSTREAM = {
    "add1": ("add1.cpp", 3000),
    "expand1": ("expand1.cpp", 60),
    "expand2": ("expand2.cpp", 15),
    "expand6": ("expand6.cpp", 100),
    "R2": ("symbench.cpp", 15),
    "R3": ("symbench.cpp", 10),
    "R5": ("symbench.cpp", 1),  # no size: 1, as the drivers require a positive one
    "R7": ("symbench.cpp", 10000),
    "R7int": ("symbench.cpp, at x = 2", 10000),
    "S1": ("symbench.cpp", 7),
    "matrix_add1": ("matrix_add1.cpp", 10000),
    "matrix_add2": ("matrix_add2.cpp", 10000),
    "matrix_mul1": ("matrix_mul1.cpp", 10000),
    "matrix_mul2": ("matrix_mul2.cpp", 10000),
}

# Smaller and larger sizes: the expansion benchmarks around the core's expansion budget (64 summands), add1 and R2 for
# their growth. bench.cpp, upstream's Google Benchmark program, runs expand1 from 2 to 64 and expand2 from 2 to 16.
SWEEPS = {
    "add1": (500, 1000, 2000, 4000),
    "expand1": (2, 4, 5, 8, 16),
    "expand2": (2, 3),
    "expand6": (8, 10, 11, 12, 20),
    "S1": (1, 2, 3),
    "R2": (10, 20, 25),
}


def plan() -> list[tuple[str, int]]:
    """Every benchmark at its upstream size, then the sweeps."""
    runs = [(name, size) for name, (_, size) in UPSTREAM.items()]
    runs += [(name, size) for name, sizes in SWEEPS.items() for size in sizes]
    return runs


def _listed(command: list[str]) -> set[str]:
    """The benchmarks a driver has."""
    out = subprocess.run([*command, "list"], check=True, capture_output=True, text=True).stdout  # noqa: S603
    return {line.split()[0] for line in out.splitlines() if line}


def _pinned(command: list[str], cpu: int | None) -> list[str]:
    return command if cpu is None else ["taskset", "-c", str(cpu), *command]


def _run(command: list[str], timeout_s: float) -> tuple[list[str], str | None]:
    """The lines a program prints, and an error when it fails or times out.

    The dynamic linker binds every symbol at load: lazily, it would resolve each function of a shared library, such as
    libmusym.so, on its first call, inside the timer.
    """
    env = {**os.environ, "LD_BIND_NOW": "1"}
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)  # noqa: S603
    except subprocess.TimeoutExpired:
        return [], f"timeout after {timeout_s} s"
    lines = [line.strip() for line in done.stdout.splitlines()]
    return lines, f"exit {done.returncode}: {done.stderr.strip()[-300:]}" if done.returncode else None


def _run_one(command: list[str], benchmark: str, size: int, timeout_s: float, cpu: int | None) -> dict:
    """One run in a process of its own; a timeout, a crash or output other than a record leaves only an `error`."""
    lines, error = _run(_pinned([*command, benchmark, str(size)], cpu), timeout_s)
    if not lines:
        return {"error": error or "no output"}
    try:
        record = json.loads(lines[-1])
    except ValueError:
        return {"error": f"unparsable output: {lines[-1][:300]}"}
    # A driver reports its own failure in the record; a failed exit after a record without one is a crash.
    if error and "error" not in record:
        return {"error": f"{error} after printing its record"}
    return record


def _create(path: pathlib.Path) -> TextIO:
    """A new file at `path`: an existing one holds earlier records, which a run with `--only` would drop."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return path.open("x")
    except FileExistsError:
        sys.exit(f"{path} exists: pass a new --out or remove it")


def _command_run(args: argparse.Namespace) -> None:
    out = pathlib.Path(args.out)
    commands = {
        "symengine": [args.symengine_suite],
        "musym": [args.musym_suite, "public"],
        "musym-core": [args.musym_suite, "core"],
    }
    available = {engine: _listed(command) for engine, command in commands.items()}
    selected = [(b, s) for b, s in plan() if not args.only or b in args.only]
    if missing := {b for b, _ in selected} - set().union(*available.values()):
        sys.exit(f"no driver lists {', '.join(sorted(missing))}: rebuild the drivers")
    with _create(out / "runs.jsonl") as f:
        for repetition in range(args.runs):
            for benchmark, size in selected:
                # Interleave the engines, in an order that rotates with the repetition.
                engines = [e for e in ENGINES if benchmark in available[e]]
                shift = repetition % len(engines)
                for engine in engines[shift:] + engines[:shift]:
                    record = _run_one(commands[engine], benchmark, size, args.timeout, args.cpu)
                    record.update(benchmark=benchmark, size=size, engine=engine, repetition=repetition)
                    f.write(json.dumps(record) + "\n")
                    f.flush()
            print(f"repetition {repetition + 1}/{args.runs} done", file=sys.stderr)


# How each upstream program prints its time: a pattern and the factor to nanoseconds. Matrix programs print the mean
# per iteration truncated to whole microseconds, the expand and add programs truncate to whole milliseconds, and
# symbench prints seconds to the nanosecond.
UPSTREAM_PROGRAMS = {
    **{name: {name: (r"^(\d+)ms$", 1e6)} for name in ("add1", "expand1", "expand2", "expand6")},
    **{
        name: {name: (r"^(\d+) microseconds$", 1e3 * UPSTREAM[name][1])}
        for name in ("matrix_add1", "matrix_add2", "matrix_mul1", "matrix_mul2")
    },
    "symbench": {name: (rf"^Time for {name} :\s+([0-9.]+)$", 1e9) for name in ("R2", "R3", "R5", "R7", "S1")},
}


def _command_crosscheck(args: argparse.Namespace) -> None:
    out = pathlib.Path(args.out)
    upstream = pathlib.Path(args.upstream)
    with _create(out / "upstream.jsonl") as f:
        for repetition in range(args.runs):
            for program, patterns in UPSTREAM_PROGRAMS.items():
                lines, error = _run(_pinned([str(upstream / program)], args.cpu), args.timeout)
                for benchmark, (pattern, to_ns) in patterns.items():
                    times = [m.group(1) for line in lines if (m := re.match(pattern, line))]
                    record = {"program": program, "benchmark": benchmark, "repetition": repetition, "ns": None}
                    if times and not error:
                        record["ns"] = float(times[0]) * to_ns
                        # A whole number of units is truncated: the run took from ns to ns + step. symbench rounds
                        # its seconds to the nanosecond.
                        if times[0].isdigit():
                            record["step_ns"] = to_ns
                    if error:
                        record["error"] = error
                    f.write(json.dumps(record) + "\n")
                    f.flush()
            print(f"repetition {repetition + 1}/{args.runs} done", file=sys.stderr)


def _load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _unchecked(reference: dict, record: dict) -> int:
    """The values SymEngine evaluates and `record` does not: a division, for example, has no value modulo the prime."""
    pairs = zip(reference["values"], record["values"], strict=True)
    return sum(v_ref is not None and v is None for p_ref, p in pairs for v_ref, v in zip(p_ref, p, strict=True))


def _shape(record: dict) -> tuple[list[int], bool]:
    """The number of values at each point, and whether the record has an intermediate result."""
    return [len(point) for point in record["values"]], "intermediate_summands" in record


def _difference(reference: dict, record: dict) -> tuple[str | None, str | None]:
    """A wrong result of `record` against `reference`, and otherwise a difference of form; None where there is none.

    Fingerprints of different shapes, from drivers built at different commits, are not compared.
    """
    if _shape(record) != _shape(reference):
        return "FINGERPRINT MISMATCH", None
    for point_ref, point in zip(reference["values"], record["values"], strict=True):
        for value_ref, value in zip(point_ref, point, strict=True):
            if value_ref is not None and value is not None and value_ref != value:
                return "VALUE MISMATCH", None
    if record.get("count") != reference.get("count"):
        return "COUNT MISMATCH", None
    summands, summands_ref = record["summands"], reference["summands"]
    if summands != summands_ref:
        form = "keeps a product" if summands < summands_ref else "has more summands"
        return None, f"{form} ({summands} vs {summands_ref} summands)"
    if record.get("intermediate_summands") != reference.get("intermediate_summands"):
        # Of equal shape, so both have an intermediate result.
        intermediate, intermediate_ref = record["intermediate_summands"], reference["intermediate_summands"]
        form = "skips an expansion" if intermediate < intermediate_ref else "expands into more summands"
        return None, f"{form} ({intermediate} vs {intermediate_ref} intermediate summands)"
    return None, None


def classify(records: dict[str, dict]) -> tuple[str, frozenset[str]]:
    """Whether musym's result is SymEngine's: equal summand counts and equal values wherever both engines evaluate.

    Returns the verdict and the musym engines whose result is SymEngine's: only those compare equal work. A suffix
    counts the values SymEngine evaluates and musym does not.
    """
    reference = records.get("symengine")
    if reference is None or "error" in reference:
        return "no SymEngine result", frozenset()
    musym = {engine: records[engine] for engine in ("musym", "musym-core") if engine in records}
    if not musym:
        return "SymEngine only", frozenset()
    verdicts = {}
    wrong = []
    unchecked = 0
    for engine, record in musym.items():
        if "error" in record:
            verdicts[engine] = f": {record['error']}"
            continue
        mismatch, form = _difference(reference, record)
        if mismatch:
            verdicts[engine] = mismatch
            wrong.append(f"{mismatch} ({engine})")
            continue
        if form:
            verdicts[engine] = f" {form}"
        unchecked = max(unchecked, _unchecked(reference, record))
    same = frozenset(musym.keys() - verdicts.keys())
    if wrong:
        return "; ".join(wrong), same
    if not verdicts:
        result = "same"
    elif len(verdicts) == len(musym) == 2 and len(set(verdicts.values())) == 1:
        result = "musym" + next(iter(verdicts.values()))
    else:
        # Name every engine, so that one engine's verdict does not read as both engines'.
        result = "; ".join(engine + verdicts.get(engine, " same") for engine in musym)
    total = sum(len(point) for point in reference["values"])
    return (f"{result} ({unchecked} of {total} values unchecked)" if unchecked else result), same


def _format_ns(ns: float) -> str:
    if ns >= 1e9:
        return f"{ns / 1e9:.2f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.1f} µs"
    return f"{ns:.0f} ns"


def _summary(records: list[dict]) -> dict | None:
    times = [r["ns"] for r in records if "ns" in r]
    if not times:
        return None
    return {
        "runs": len(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "maxrss_kb": statistics.median(r["maxrss_kb"] for r in records if "maxrss_kb" in r),
        "nodes": next((r["nodes"] for r in records if "nodes" in r), None),
        # The repetitions of the timed operation, which the drivers report for a benchmark that repeats one.
        "iterations": next((r["iterations"] for r in records if "iterations" in r), None),
        "first_ns": statistics.median(firsts)
        if (firsts := [r["first_ns"] for r in records if "first_ns" in r])
        else None,
    }


def _result(by_engine: dict[str, list[dict]]) -> tuple[str, frozenset[str]]:
    """The verdicts of every repetition, and the musym engines whose result is SymEngine's in every repetition.

    Repetitions that agree give one verdict; otherwise the result lists each verdict with its count.
    """
    by_repetition: dict[int, dict[str, dict]] = collections.defaultdict(dict)
    for engine, records in by_engine.items():
        for record in records:
            by_repetition[record.get("repetition", 0)][engine] = record
    classified = [classify(records) for records in by_repetition.values()]
    same = frozenset.intersection(*(engines for _, engines in classified))
    verdicts = collections.Counter(verdict for verdict, _ in classified)
    if len(verdicts) == 1:
        return next(iter(verdicts)), same
    total = len(by_repetition)
    return "differs between runs: " + "; ".join(f"{v} ({n} of {total})" for v, n in verdicts.most_common()), same


class _Row(TypedDict):
    """One benchmark and size of the report."""

    benchmark: str
    size: int
    upstream_size: bool
    summaries: dict[str, dict | None]
    result: str
    # The musym engines whose result is SymEngine's in every run: only they get a ratio.
    same: frozenset[str]


def _report_rows(runs: list[dict]) -> list[_Row]:
    grouped: dict[tuple[str, int], dict[str, list[dict]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for record in runs:
        grouped[(record["benchmark"], record["size"])][record["engine"]].append(record)
    rows: list[_Row] = []
    for (benchmark, size), by_engine in grouped.items():
        result, same = _result(by_engine)
        rows.append(
            {
                "benchmark": benchmark,
                "size": size,
                "upstream_size": UPSTREAM[benchmark][1] == size,
                "summaries": {engine: _summary(records) for engine, records in by_engine.items()},
                "result": result,
                "same": same,
            }
        )
    order = {name: i for i, name in enumerate(UPSTREAM)}
    rows.sort(key=lambda row: (not row["upstream_size"], order[row["benchmark"]], row["size"]))
    return rows


def _time_cell(s: dict | None) -> str:
    if s is None:
        return "—"
    cell = f"{_format_ns(s['median'])} [{_format_ns(s['min'])}-{_format_ns(s['max'])}]"
    if s["iterations"]:
        cell += f"<br>{_format_ns(s['median'] / s['iterations'])}/it"
    return cell


def _ratio_cell(numerator: dict | None, denominator: dict | None) -> str:
    if numerator is None or denominator is None or denominator["median"] == 0:
        return "—"
    return f"{numerator['median'] / denominator['median']:.2f}"


def _print_table(rows: list[_Row]) -> None:
    print(
        "| benchmark | size | SymEngine | musym | musym-core | musym / SymEngine | core / SymEngine "
        "| max RSS (KiB) S / m | result |"
    )
    print("|---|---:|---|---|---|---:|---:|---|---|")
    for row in rows:
        s = row["summaries"]
        # A ratio only for an engine that computed SymEngine's result in every run.
        musym, core = (
            _ratio_cell(s.get(e), s.get("symengine") if e in row["same"] else None) for e in ("musym", "musym-core")
        )
        rss = " / ".join(
            f"{summary['maxrss_kb']:.0f}" if (summary := s.get(e)) else "—" for e in ("symengine", "musym")
        )
        print(
            f"| {row['benchmark']} | {row['size']} | {_time_cell(s.get('symengine'))} | "
            f"{_time_cell(s.get('musym'))} | {_time_cell(s.get('musym-core'))} | {musym} | {core} | "
            f"{rss} | {row['result']} |"
        )


def _print_first_iterations(rows: list[_Row]) -> None:
    print(
        "| benchmark | SymEngine first | SymEngine mean | musym first | musym mean | musym-core first "
        "| musym-core mean | core nodes |"
    )
    print("|---|---|---|---|---|---|---|---:|")
    for row in rows:
        s = row["summaries"]
        if not row["upstream_size"] or not any(summary and summary["first_ns"] is not None for summary in s.values()):
            continue
        cells = []
        for engine in ENGINES:
            engine_summary = s.get(engine)
            if engine_summary is None:
                cells += ["—", "—"]
                continue
            first = engine_summary["first_ns"]
            cells += [
                _format_ns(first) if first is not None else "—",
                _format_ns(engine_summary["median"] / engine_summary["iterations"]),
            ]
        nodes = core_summary["nodes"] if (core_summary := s.get("musym-core")) else "—"
        print(f"| {row['benchmark']} | {' | '.join(cells)} | {nodes} |")


def _interval(low: float, high: float, fmt: Callable[[float], str]) -> str:
    """`low` to `high`, or one value when both print alike."""
    return fmt(low) if fmt(low) == fmt(high) else f"{fmt(low)}-{fmt(high)}"


def _print_crosscheck(upstream: list[dict], rows: list[_Row]) -> None:
    by_benchmark: dict[str, list[dict]] = collections.defaultdict(list)
    failures: collections.Counter[str] = collections.Counter()
    for record in upstream:
        if record["ns"] is None:
            failures[record["benchmark"]] += 1
        else:
            by_benchmark[record["benchmark"]].append(record)
    suite = {row["benchmark"]: row["summaries"].get("symengine") for row in rows if row["upstream_size"]}
    print(
        "| benchmark | upstream program | upstream program (median) | symengine-suite (median) | suite / upstream "
        "| runs without a time |"
    )
    print("|---|---|---|---|---:|---:|")
    for benchmark in dict.fromkeys(record["benchmark"] for record in upstream):
        records = by_benchmark[benchmark]
        s = suite.get(benchmark)
        upstream_cell, ratio = "—", "—"
        if records:
            # The median printed time and the time it stands for at most: a matrix program that prints 1 µs per
            # iteration took up to 2 µs.
            low = statistics.median(r["ns"] for r in records)
            high = low + max(r.get("step_ns", 0) for r in records)
            upstream_cell = f"< {_format_ns(high)}" if low == 0 else _interval(low, high, _format_ns)
            if s and high:
                ratio = (
                    f"> {s['median'] / high:.2f}"
                    if low == 0
                    else _interval(s["median"] / high, s["median"] / low, "{:.2f}".format)
                )
        suite_cell = _format_ns(s["median"]) if s else "—"
        print(
            f"| {benchmark} | {UPSTREAM[benchmark][0]} | {upstream_cell} | {suite_cell} | {ratio} "
            f"| {failures[benchmark]} |"
        )


def _command_report(args: argparse.Namespace) -> None:
    out = pathlib.Path(args.out)
    rows = _report_rows(_load(out / "runs.jsonl"))
    if not rows:
        sys.exit(f"no runs in {out / 'runs.jsonl'}")
    # The runs with a time, which the medians cover; an engine that failed every run has no summary.
    runs = min((s["runs"] for row in rows for s in row["summaries"].values() if s), default=0)
    print(f"# musym and SymEngine on SymEngine's benchmarks\n\nMedian [min-max] of {runs} runs, one process per run.\n")
    print("## Upstream sizes\n")
    _print_table([row for row in rows if row["upstream_size"]])
    print("\n## Sweeps\n")
    _print_table([row for row in rows if not row["upstream_size"]])
    print("\n## Repeated operations: first iteration and mean\n")
    _print_first_iterations(rows)
    upstream = _load(out / "upstream.jsonl")
    if upstream:
        print("\n## SymEngine's own programs\n")
        print(
            "Upstream programs truncate to whole milliseconds (add, expand) or whole microseconds per iteration "
            "(matrix), so their times and ratios are ranges.\n"
        )
        _print_crosscheck(upstream, rows)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="python -m musym_bench.symengine", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    repeated = argparse.ArgumentParser(add_help=False)
    repeated.add_argument("--out", required=True)
    repeated.add_argument("--runs", type=int, default=11)
    repeated.add_argument("--timeout", type=float, default=600)
    repeated.add_argument("--cpu", type=int, help="pin every process to this CPU")
    run = commands.add_parser("run", parents=[repeated], help="run the plan with every engine")
    run.add_argument("--musym-suite", required=True)
    run.add_argument("--symengine-suite", required=True)
    run.add_argument("--only", nargs="*", choices=UPSTREAM, help="run only these benchmarks")
    run.set_defaults(func=_command_run)
    crosscheck = commands.add_parser("crosscheck", parents=[repeated], help="run SymEngine's own benchmark programs")
    crosscheck.add_argument("--upstream", required=True, help="SymEngine's build/benchmarks directory")
    crosscheck.set_defaults(func=_command_crosscheck)
    report = commands.add_parser("report", help="print the Markdown report")
    report.add_argument("--out", required=True)
    report.set_defaults(func=_command_report)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
