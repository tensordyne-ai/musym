# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Run musym and Z3 on SMT-COMP single-query benchmarks and compare the results with the competition results.

`run` starts a separate process for each selected benchmark, applies a wall-clock limit, and writes one JSON record
per benchmark to `OUT/<answerer>.jsonl`. `report` uses these records, the official benchmark statuses, and the
competition results to produce a Markdown report. See bench/smtlib/README.md.
"""

# ruff: noqa: T201  # a command-line tool that prints its report

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import json
import os
import pathlib
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import z3

from musym_bench import referee

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

MUSYM_ANSWERERS = ("musym-low", "musym-medium", "musym-high", "musym-medium-sat", "musym-high-sat")
ANSWERERS = (*MUSYM_ANSWERERS, "z3")
LOGICS = ("QF_IDL", "QF_LIA", "QF_NIA")
OFFICIAL_LIMIT_S = 1200


@dataclass(frozen=True)
class Benchmark:
    """One benchmark from the official selection."""

    logic: str
    family: str
    path: str  # relative to the benchmark root: non-incremental/<logic>/<family path>/<name>
    status: str  # sat, unsat or unknown, from the benchmark's metadata


def _file_key(file: dict) -> str:
    return "non-incremental/{}/{}/{}".format(file["logic"], "/".join(file["family"]), file["name"])


def load_official_results(official: pathlib.Path, year: int, logics: set[str]) -> list[dict]:
    """Read the single-query results for `year` and `logics`, with one row per solver and benchmark."""
    with gzip.open(official / f"results-sq-{year}.json.gz") as f:
        return [r for r in json.load(f)["results"] if r["file"]["logic"] in logics]


def load_selection(
    official: pathlib.Path, year: int, logics: Iterable[str], results: list[dict] | None = None
) -> list[Benchmark]:
    """Find benchmarks in the official single-query results for `year` and `logics`. Sort them by path.

    Pass `results` to reuse official results already in memory.
    """
    wanted = set(logics)
    with gzip.open(official / f"benchmarks-{year}.json.gz") as f:
        statuses = {
            _file_key(b["file"]): b["status"] for b in json.load(f)["non_incremental"] if b["file"]["logic"] in wanted
        }
    selected = {}
    for row in results if results is not None else load_official_results(official, year, wanted):
        key = _file_key(row["file"])
        selected[key] = Benchmark(row["file"]["logic"], row["file"]["family"][0], key, statuses.get(key, "unknown"))
    return [selected[k] for k in sorted(selected)]


STACK_BYTES = 256 << 20


def _limits(memory_bytes: int) -> Callable[[], None]:
    """Return a function that sets the soft address-space and stack limits for a benchmark process.

    The SMT-LIB translator derives its maximum nesting depth from the soft stack limit. A separate stack limit reduces
    the risk that deep terms exhaust the address space and crash the process before it can report `memout`.

    Request `memory_bytes` for the address space and `STACK_BYTES` for the stack, capped at the existing hard limits.
    `run` and `fidelity` need Linux because macOS cannot limit a process's address space.
    """

    def apply() -> None:
        for limit, wanted in ((resource.RLIMIT_AS, memory_bytes), (resource.RLIMIT_STACK, STACK_BYTES)):
            _, hard = resource.getrlimit(limit)
            soft = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
            resource.setrlimit(limit, (soft, hard))

    return apply


def run_limited(command: Sequence[str], timeout_s: float, memory_bytes: int) -> tuple[str, float, float, int]:
    """Run `command` in a separate process group and send SIGKILL to the group after `timeout_s` seconds.

    A child can deadlock in `preexec_fn` if it needs a lock held by another thread at fork. This callback calls only
    `getrlimit` and `setrlimit`. A separate wrapper would add its startup time to every wall-time measurement.

    Return stdout, wall time, user plus system CPU time, and the exit code (`-9` for SIGKILL).
    """
    with tempfile.TemporaryFile() as out:
        start = time.monotonic()
        process = subprocess.Popen(  # noqa: S603
            command,
            stdout=out,
            stderr=subprocess.DEVNULL,
            preexec_fn=_limits(memory_bytes),  # noqa: PLW1509
            start_new_session=True,
        )
        timer = threading.Timer(timeout_s, lambda: os.killpg(process.pid, signal.SIGKILL))
        timer.start()
        # Keep the process ID until the timer stops so the timer cannot kill a group that reuses the ID.
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        wall = time.monotonic() - start
        timer.cancel()
        timer.join()
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        return out.read().decode(errors="replace"), wall, usage.ru_utime + usage.ru_stime, process.returncode


def command_for(answerer: str, tool: pathlib.Path, z3: str, script: pathlib.Path, timeout_s: float) -> list[str]:
    """The command line that answers `script`."""
    if answerer.endswith("-sat"):
        return [str(tool), "smt", answerer.removesuffix("-sat"), str(script), "--satisfiable"]
    if answerer in MUSYM_ANSWERERS:
        return [str(tool), "smt", answerer, str(script)]
    # Z3 can return `unknown` at its own timeout. Set it after the harness limit so the harness records `timeout`.
    return [z3, f"-T:{int(timeout_s) + 1}", str(script)]


def answer_one(  # noqa: PLR0913
    answerer: str, tool: pathlib.Path, z3: str, root: pathlib.Path, bench: Benchmark, timeout_s: float, memory: int
) -> dict:
    """Runs one benchmark and returns its JSON record."""
    out, wall, cpu, code = run_limited(command_for(answerer, tool, z3, root / bench.path, timeout_s), timeout_s, memory)
    record: dict = {"file": bench.path, "logic": bench.logic, "family": bench.family, "status": bench.status}
    record |= {"wall_s": round(wall, 4), "cpu_s": round(cpu, 4), "exit": code}
    if code == -signal.SIGKILL and wall >= timeout_s:
        record["answer"] = "timeout"
    elif code < 0:
        record["answer"] = "error"
    elif answerer in MUSYM_ANSWERERS:
        try:
            # The harness's fields win: the tool's `logic` is the script's `set-logic`, not the benchmark's logic.
            record |= {k: v for k, v in json.loads(out.strip().splitlines()[-1]).items() if k not in record}
        except (ValueError, IndexError):
            record["answer"] = "error"
    else:
        first = out.strip().splitlines()[0] if out.strip() else ""
        record["answer"] = first if first in ("sat", "unsat", "unknown") else "error"
    return record


def _complete_lines(text: str) -> str:
    """Return text through the last newline. An interrupted run can leave a partial record after it."""
    return text[: text.rfind("\n") + 1]


def read_records(out: pathlib.Path, answerer: str) -> dict[str, dict]:
    """The complete records of `answerer` in `out`, by benchmark path."""
    path = out / f"{answerer}.jsonl"
    if not path.exists():
        return {}
    lines = _complete_lines(path.read_text()).splitlines()
    return {r["file"]: r for r in (json.loads(line) for line in lines if line.strip())}


def run(args: argparse.Namespace) -> None:
    """Run the selected benchmarks that have no complete record for the answerer."""
    selection = load_selection(args.official, args.year, args.logics)
    if args.families:
        selection = [b for b in selection if b.family in args.families]
    if args.limit:
        selection = selection[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    for answerer in args.answerers:
        path = args.out / f"{answerer}.jsonl"
        text = path.read_text() if path.exists() else ""
        if (complete := _complete_lines(text)) != text:
            path.write_text(complete)  # A partial line would corrupt the next appended record.
        completed_paths = set(read_records(args.out, answerer))
        pending = [b for b in selection if b.path not in completed_paths]
        print(f"{answerer}: {len(pending)} of {len(selection)} benchmarks to run", file=sys.stderr)
        started = time.monotonic()
        with path.open("a") as output, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            futures = [
                pool.submit(
                    answer_one, answerer, args.tool, args.z3, args.benchmarks, b, args.timeout, args.memory_gb << 30
                )
                for b in pending
            ]
            try:
                for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    output.write(json.dumps(future.result()) + "\n")
                    output.flush()
                    if i % 200 == 0:
                        print(f"  {i}/{len(pending)} in {time.monotonic() - started:.0f} s", file=sys.stderr)
            except BaseException:
                # Cancel queued work on a start failure or interrupt. The next run uses the records already written.
                pool.shutdown(cancel_futures=True)
                raise


# Report.

SOLVED = ("sat", "unsat")
SOLVED_COLUMNS = ("solved", "sat", "unsat")
CLASSES = (
    "correct-unsat",
    "correct-sat",
    "wrong",
    "unchecked",
    "unknown",
    "unsupported",
    "timeout",
    "memout",
    "error",
    "missing",
)


def expected_answer(bench: Benchmark, official: dict[str, dict[str, dict]]) -> str | None:
    """Use the benchmark's status if known. Otherwise, require all official `sat` and `unsat` answers to agree."""
    if bench.status in SOLVED:
        return bench.status
    answers = {r["result"] for r in official.get(bench.path, {}).values() if r["result"] in SOLVED}
    return answers.pop() if len(answers) == 1 else None


def classify(record: dict | None, expected: str | None) -> str:
    """One of `CLASSES`."""
    if record is None:
        return "missing"
    answer = record["answer"]
    if answer in SOLVED:
        if expected is None:
            return "unchecked"
        return f"correct-{answer}" if answer == expected else "wrong"
    if answer == "unknown" and record.get("errors"):
        return "error"  # A query that threw might have decided the benchmark.
    return answer if answer in ("unknown", "unsupported", "timeout", "memout") else "error"


def structure(record: dict) -> str:
    """Classify the translation by its Boolean constants, Boolean structure, or conjunction of comparisons."""
    if record.get("bool_constants"):
        return "Boolean constants"
    if record.get("encoded") or record.get("lifted_ite"):
        return "Boolean structure"
    return "conjunction of comparisons"


def _row(cells: Iterable[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header: Sequence[str], rows: Iterable[Sequence[object]], right: int = 1) -> list[str]:
    align = ["---"] * right + ["---:"] * (len(header) - right)
    return [_row(header), _row(align), *(_row(r) for r in rows), ""]


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _checked(answer: str, expected: str | None) -> str:
    """`answer`, or `wrong` when it contradicts the expected answer."""
    return "wrong" if answer in SOLVED and expected is not None and answer != expected else answer


@dataclass
class Results:
    """Selected benchmarks, expected answers, and official and local results for the report."""

    selection: list[Benchmark]
    official: dict[str, dict[str, dict]]
    expected: dict[str, str | None]
    records: dict[str, dict[str, dict]]
    logics: list[str]
    timeout: float

    @property
    def musym(self) -> list[str]:
        """The musym answerers with records."""
        return [a for a in self.records if a in MUSYM_ANSWERERS]

    def outcome(self, answerer: str, bench: Benchmark) -> str:
        """The answerer's outcome class on `bench`."""
        return classify(self.records[answerer].get(bench.path), self.expected[bench.path])

    def benchmarks_for(self, logic: str) -> list[Benchmark]:
        """The selected benchmarks of `logic`."""
        return [b for b in self.selection if b.logic == logic]

    def solvers(self, benches: Iterable[Benchmark]) -> list[str]:
        """The official solvers with results on `benches`, without the competition's reference builds."""
        return sorted({s for b in benches for s in self.official[b.path] if not s.endswith(("-base", "-debug"))})

    def official_answers(self, solver: str, benches: Iterable[Benchmark]) -> list[tuple[str, float]]:
        """The official solver's checked answers on `benches`, with their wall times."""
        return [
            (_checked(r["result"], self.expected[b.path]), r["wallclock_time"])
            for b in benches
            if (r := self.official[b.path].get(solver))
        ]

    def local_answers(self, answerer: str, benches: Iterable[Benchmark]) -> list[tuple[str, float]]:
        """The local answerer's checked answers on `benches`, with their wall times."""
        return [
            (_checked(r["answer"], self.expected[b.path]), r["wall_s"])
            for b in benches
            if (r := self.records[answerer].get(b.path))
        ]


MAX_FIT_ASSERTIONS = 256  # musym's predicate limit for one ISL domain


def fits_musym(results: Results, bench: Benchmark) -> bool:
    """Whether musym translated `bench` into a conjunction of at most `MAX_FIT_ASSERTIONS` comparisons."""
    translated = [r for a in results.musym if (r := results.records[a].get(bench.path)) and "assertions" in r]
    return bool(translated) and all(
        structure(r) == "conjunction of comparisons" and r["assertions"] <= MAX_FIT_ASSERTIONS for r in translated
    )


def _solved_cells(answers: list[tuple[str, float]], limit: float) -> list[int]:
    """Count solved, `sat`, and `unsat` answers within `limit` seconds of wall time."""
    within = [a for a, wall in answers if a in SOLVED and wall <= limit]
    return [len(within), within.count("sat"), within.count("unsat")]


def fit_section(results: Results) -> list[str]:
    """Count solved benchmarks within the local time limit for conjunctions within the comparison limit."""
    rows = []
    for logic in results.logics:
        fit = [b for b in results.benchmarks_for(logic) if fits_musym(results, b)]
        expected = collections.Counter(results.expected[b.path] or "unknown" for b in fit)
        solved = [
            [logic, s, *_solved_cells(results.official_answers(s, fit), results.timeout)] for s in results.solvers(fit)
        ]
        for answerer in results.records:
            answers = results.local_answers(answerer, fit)
            coverage = "" if len(answers) == len(fit) else f" {len(answers)}/{len(fit)}"
            solved.append([logic, f"{answerer}*{coverage}", *_solved_cells(answers, results.timeout)])
        rows += sorted(solved, key=lambda r: -int(r[2]))
        rows.append([logic, f"**{len(fit)} benchmarks**", "", expected["sat"], expected["unsat"]])
    return [
        "## Benchmarks that fit musym",
        "",
        f"These benchmarks translate into a conjunction of at most {MAX_FIT_ASSERTIONS} comparisons, with no "
        "Boolean structure or Boolean constants. This is the shape of query musym is designed for, and the limit is "
        "musym's predicate limit for one ISL domain. "
        f"The table counts answers within {results.timeout:g} s of recorded wall time. Rows marked `*` show local "
        "runs. The last row for each logic gives the expected `sat` and `unsat` counts.",
        "",
        *_table(["logic", "solver", "solved", "sat", "unsat"], rows, right=2),
    ]


def selection_section(results: Results) -> list[str]:
    """The expected answers per logic."""
    rows = []
    for logic in results.logics:
        counts = collections.Counter(results.expected[b.path] or "unknown" for b in results.benchmarks_for(logic))
        rows.append([logic, len(results.benchmarks_for(logic)), counts["sat"], counts["unsat"], counts["unknown"]])
    return ["## Selection", "", *_table(["logic", "benchmarks", "sat", "unsat", "unknown"], rows)]


def outcomes_section(results: Results) -> list[str]:
    """Each answerer's outcomes per logic."""
    lines = ["## Outcomes", ""]
    for logic in results.logics:
        rows = []
        for a in results.records:
            counts = collections.Counter(results.outcome(a, b) for b in results.benchmarks_for(logic))
            rows.append([a, *(counts[c] for c in CLASSES)])
        lines += [f"### {logic}", "", *_table(["answerer", *CLASSES], rows)]
    return lines


PUBLISHED_FAST_S = 24  # The competition derives its "24 seconds" category from the same runs.


def official_section(results: Results) -> list[str]:
    """Compare official solver results with local results for each logic.

    Count `sat` and `unsat` answers unless they contradict an expected answer. The competition reports no wrong
    answers in these logics, so the official counts match the competition's published results.
    """
    limit = results.timeout
    lines = [
        "## Against the published results",
        "",
        f"Official rows use wall times recorded on the competition's machines with a limit of {OFFICIAL_LIMIT_S} s. "
        f'The {PUBLISHED_FAST_S} s columns match its "24 seconds" category for official runs. Every row also counts '
        f"answers within the local limit of {limit:g} s. Rows marked `*` show local runs and leave the "
        f"{OFFICIAL_LIMIT_S} s columns empty. Each limit has columns for total solved, `sat`, and `unsat`.",
        "",
    ]
    for logic in results.logics:
        benches = results.benchmarks_for(logic)
        rows = []
        for solver in results.solvers(benches):
            answers = results.official_answers(solver, benches)
            cells = [*_solved_cells(answers, OFFICIAL_LIMIT_S), *_solved_cells(answers, PUBLISHED_FAST_S)]
            rows.append([solver, *cells, *_solved_cells(answers, limit)])
        for answerer in results.records:
            answers = results.local_answers(answerer, benches)
            coverage = f"{len(answers)}/{len(benches)}" if len(answers) < len(benches) else ""
            fast, local = _solved_cells(answers, PUBLISHED_FAST_S), _solved_cells(answers, limit)
            rows.append([f"{answerer}* {coverage}".strip(), "", "", "", *fast, *local])
        rows.sort(key=lambda r: -int(r[-3]))
        header = [
            f"{t} {k}"
            for t in (f"{OFFICIAL_LIMIT_S} s", f"{PUBLISHED_FAST_S} s", f"{limit:g} s")
            for k in SOLVED_COLUMNS
        ]
        lines += [f"### {logic} ({len(benches)} benchmarks)", "", *_table(["solver", *header], rows)]
    return lines


def family_section(results: Results, answerer: str) -> list[str]:
    """The answerer's outcomes per family, and why benchmarks are unsupported."""
    records = results.records[answerer]
    rows = []
    for logic, family in sorted({(b.logic, b.family) for b in results.selection}):
        benches = [b for b in results.selection if b.logic == logic and b.family == family]
        outcomes = collections.Counter(results.outcome(answerer, b) for b in benches)
        unsat = sum(results.expected[b.path] == "unsat" for b in benches)
        translated = [r for b in benches if (r := records.get(b.path)) and r.get("assertions")]
        assertions = sum(r["assertions"] for r in translated)
        literals = f"{sum(r['literals'] for r in translated) / assertions:.0%}" if assertions else "-"
        limits = outcomes["timeout"] + outcomes["memout"]
        counts = [outcomes[c] for c in ("correct-unsat", "wrong", "unsupported", "unknown")]
        rows.append([logic, family, len(benches), unsat, *counts, limits, literals])
    header = [
        "logic",
        "family",
        "benchmarks",
        "unsat",
        "decided",
        "wrong",
        "unsupported",
        "unknown",
        "limit",
        "literals",
    ]
    reasons = collections.Counter(r.get("reason", "?") for r in records.values() if r["answer"] == "unsupported")
    return [
        f"## {answerer} per family",
        "",
        "The `unsat` column counts benchmarks with an expected `unsat` answer. The `decided` column counts correct "
        "`unsat` answers. The `limit` column combines `timeout` and `memout`. The `literals` column shows the share "
        "of translated assertions that consist of one comparison.",
        "",
        *_table(header, rows, right=2),
        f"### {answerer}: unsupported reasons",
        "",
        *_table(["reason", "benchmarks"], reasons.most_common()),
    ]


def structure_section(results: Results) -> list[str]:
    """Group each musym answerer's outcomes by translation structure for benchmarks expected to be unsatisfiable."""
    rows = []
    for a in results.musym:
        groups: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        for b in results.selection:
            r = results.records[a].get(b.path)
            if r is None or results.expected[b.path] != "unsat" or r["answer"] in ("unsupported", "error"):
                continue
            if "assertions" in r:
                groups[structure(r)][results.outcome(a, b)] += 1
            elif r["answer"] in ("timeout", "memout"):
                groups["not reported"][results.outcome(a, b)] += 1
        for name, counts in sorted(groups.items()):
            limits = counts["timeout"] + counts["memout"]
            rows.append([a, name, counts.total(), counts["correct-unsat"], counts["unknown"], limits])
    return [
        "## Unsat benchmarks by structure",
        "",
        "The table groups benchmarks with an expected `unsat` answer by the reported translation structure. "
        "If a run reaches a time or memory limit before it reports its translation, it appears under `not reported`. "
        "Unsupported and failed runs are left out.",
        "",
        *_table(["answerer", "structure", "benchmarks", "decided", "unknown", "limit"], rows, right=2),
    ]


def strategies_section(results: Results) -> list[str]:
    """Count correct and wrong answers by effort level, logic, and strategy, including the combined strategies."""
    rows = []
    for effort in ("musym-medium", "musym-high"):
        strategies = [a for a in (effort, f"{effort}-sat") if a in results.records]
        if not strategies:
            continue
        groups = [(a, [a]) for a in strategies]
        if len(strategies) > 1:
            groups.append((" + ".join(strategies), strategies))
        for logic in results.logics:
            for name, members in groups:
                outcomes = [{results.outcome(a, b) for a in members} for b in results.benchmarks_for(logic)]
                unsat = sum("correct-unsat" in o for o in outcomes)
                sat = sum("correct-sat" in o for o in outcomes)
                rows.append([name, logic, unsat, sat, sum("wrong" in o for o in outcomes)])
    return [
        "## Strategies",
        "",
        "For each effort level, `musym-E` asks whether an assertion is false under the other assertions. "
        "`musym-E-sat` asks whether all assertions are satisfiable together. In a combined row, a benchmark counts "
        "as correct if either strategy answers correctly and as wrong if either answers incorrectly.",
        "",
        *_table(["answerers", "logic", "correct unsat", "correct sat", "wrong"], rows, right=2),
    ]


def time_section(results: Results) -> list[str]:
    """Compare median times on the benchmarks each musym answerer answers correctly."""
    rows = []
    z3_records = results.records.get("z3", {})
    for a in results.musym:
        decided = [b for b in results.selection if results.outcome(a, b).startswith("correct")]
        musym_wall_times = [results.records[a][b.path]["wall_s"] for b in decided]
        reasoning = [results.records[a][b.path].get("reason_s", 0.0) for b in decided]
        z3_times = [z3_records[b.path]["wall_s"] for b in decided if b.path in z3_records]
        fastest_official_times = [
            min(times)
            for b in decided
            if (
                times := [
                    t
                    for s in results.solvers([b])
                    for answer, t in results.official_answers(s, [b])
                    if answer in SOLVED
                ]
            )
        ]
        cells = [_median(musym_wall_times), _median(reasoning), _median(z3_times), _median(fastest_official_times)]
        rows.append([a, len(decided), *(f"{c:.3f}" for c in cells)])
    return [
        "## Time on the benchmarks each musym answerer decides",
        "",
        "Each row uses the benchmarks that the musym answerer answers correctly. The musym and Z3 times come from "
        "local runs. For each benchmark, the official time is the fastest `sat` or `unsat` answer on the "
        "competition's machines.",
        "",
        *_table(["answerer", "decided", "wall s", "reasoning s", "z3 wall s", "fastest official s"], rows),
    ]


def report(args: argparse.Namespace) -> None:
    """Prints the Markdown report of the records in `args.out`."""
    rows = load_official_results(args.official, args.year, set(args.logics))
    selection = load_selection(args.official, args.year, args.logics, rows)
    official: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for row in rows:
        official[_file_key(row["file"])][row["solver"]] = row
    records = {a: read_records(args.out, a) for a in args.answerers if (args.out / f"{a}.jsonl").exists()}
    expected = {b.path: expected_answer(b, official) for b in selection}
    results = Results(selection, official, expected, records, args.logics, args.timeout)
    lines = [f"# musym on SMT-COMP {args.year} single-query benchmarks", ""]
    lines += [f"The local wall-clock limit is {args.timeout:g} s. The official limit is {OFFICIAL_LIMIT_S} s.", ""]
    lines += fit_section(results) + selection_section(results) + outcomes_section(results) + official_section(results)
    for a in results.musym:
        lines += family_section(results, a)
    lines += strategies_section(results) + structure_section(results) + time_section(results)
    print("\n".join(lines))


def translated_verdict(tool: pathlib.Path, script: pathlib.Path, timeout_s: float) -> str:
    """Ask Z3 whether the translated predicates of `script` and their definedness conditions can all hold.

    Return `sat`, `unsat`, or `unknown` for a checked translation. Return `unsupported` if musym or the referee cannot
    translate the input, `memout` or `timeout` on a resource limit, or `error` on tool failure or invalid output.
    """
    out, _, _, code = run_limited([str(tool), "smt", "musym-low", str(script), "--print-facts"], timeout_s, 8 << 30)
    if code != 0:
        return "timeout" if code == -signal.SIGKILL else "error"
    lines = out.splitlines()
    try:
        answer = json.loads(lines[-1])["answer"]
    except (ValueError, IndexError, KeyError):
        return "error"
    # A failed translation can leave an incomplete list of facts on stdout.
    if answer in ("unsupported", "memout", "error"):
        return answer
    facts = [line.split("\t", 1)[1] for line in lines if line.startswith("fact\t")]
    encoder = referee.Encoder()
    try:
        terms = [encoder.relation(f) for f in facts]
    except (referee.UnsupportedError, RecursionError):
        return "unsupported"
    solver = z3.Solver(ctx=encoder.context)
    solver.set("timeout", int(timeout_s * 1000))
    solver.add(*terms, *encoder.defined)
    return str(solver.check())


def fidelity(args: argparse.Namespace) -> None:
    """Use Z3 to check the translated predicates of a sample of benchmarks with known statuses."""
    selection = [b for b in load_selection(args.official, args.year, args.logics) if b.status in SOLVED]
    by_family: dict[tuple[str, str], list[Benchmark]] = collections.defaultdict(list)
    for b in selection:
        by_family[(b.logic, b.family)].append(b)
    sample = [b for benches in by_family.values() for b in benches[: args.per_family]]
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        verdicts = pool.map(lambda b: translated_verdict(args.tool, args.benchmarks / b.path, args.timeout), sample)
        for b, v in zip(sample, verdicts, strict=True):
            counts[(b.status, v)] += 1
            if v in SOLVED and v != b.status:
                print(f"MISMATCH {b.path}: status {b.status}, translation {v}")
    for (status, v), n in sorted(counts.items()):
        print(f"status {status}, translation {v}: {n}")


def select(args: argparse.Namespace) -> None:
    """Print one selected benchmark path per line for use with `tar -T`."""
    for bench in load_selection(args.official, args.year, args.logics):
        print(bench.path)


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the command named on the command line."""
    parser = argparse.ArgumentParser(prog="python -m musym_bench.smtcomp", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    official = argparse.ArgumentParser(add_help=False)
    official.add_argument(
        "official", type=pathlib.Path, help="directory containing benchmarks-YEAR.json.gz and results-sq-YEAR.json.gz"
    )
    official.add_argument("--year", type=int, default=2026)
    official.add_argument("--logics", nargs="+", default=list(LOGICS))
    tool = argparse.ArgumentParser(add_help=False)
    tool.add_argument("--tool", type=pathlib.Path, required=True, help="the musym-bench executable")
    tool.add_argument("--benchmarks", type=pathlib.Path, required=True, help="the extracted SMT-LIB release")
    tool.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    for name in ("run", "report"):
        sub = commands.add_parser(name, parents=[official, tool] if name == "run" else [official])
        sub.add_argument("out", type=pathlib.Path)
        sub.add_argument("--answerers", nargs="+", default=list(ANSWERERS), choices=ANSWERERS)
        sub.add_argument("--timeout", type=float, default=60.0, help="wall-clock limit per benchmark, in seconds")
    commands.add_parser("select", parents=[official], help="print the paths of the selected benchmarks")
    check = commands.add_parser("fidelity", parents=[official, tool], help="check a sample of translations with Z3")
    check.add_argument("--per-family", type=int, default=3)
    check.add_argument("--timeout", type=float, default=30.0)
    run_command = commands.choices["run"]
    run_command.add_argument("--z3", default="z3", help="path to the Z3 executable")
    run_command.add_argument("--memory-gb", type=int, default=8, help="address-space limit per benchmark, in GiB")
    run_command.add_argument("--families", nargs="+", help="run only benchmarks in these families")
    run_command.add_argument("--limit", type=int, help="run only the first N selected benchmarks")
    args = parser.parse_args(argv)
    {"run": run, "report": report, "fidelity": fidelity, "select": select}[args.command](args)


if __name__ == "__main__":
    main()
