# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Checks musym's query recorder (MUSYM_RECORD) from several threads.

usage: python -m musym_bench.recording_check TOOL CORPUS [--queries N] [--threads N]

The recorder must retain every query, count every call made by `check`, and preserve query order on replay. The test
records `TOOL check` on one query of each kind followed by the first N queries of CORPUS, then on
that recording. Each query is asked once in file order, once isolated, once shuffled and once per thread.

Recording prints queries and facts in the core printer's syntax, so the first recording is checked by its kinds and
total calls rather than its text. Queries that build `min`, `max` or `abs` would add `canon` queries during parsing.
"""

# ruff: noqa: T201  # a test that prints why it fails

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

from musym_bench.corpus import FACT_SEPARATOR, merge_recordings

KINDS: tuple[str, ...] = ("prove", "sign", "range", "canon")
# One query of each kind, none of which the recorder skips as a literal or a decided proof.
FACTS = FACT_SEPARATOR.join(["Contains(i, Integers)", "Contains(n, Integers)", "0 <= i", "i + 1 <= n"])
QUERIES_OF_EVERY_KIND = "".join(
    f"{kind}\t1\t{text}\t{FACTS}\n"
    for kind, text in zip(KINDS, ["i <= n", "n - i", "i + 1", "floor((1/8)*n)"], strict=True)
)


def record(tool: str, corpus: pathlib.Path, out: pathlib.Path, threads: int) -> list[list[str]]:
    """The columns of each query that `check` on `corpus` records, merged into `out`."""
    prefix = out.with_suffix("")
    environment = {**os.environ, "MUSYM_RECORD": str(prefix)}
    command = [tool, "check", str(corpus), "--threads", str(threads)]
    subprocess.run(command, env=environment, check=True)  # noqa: S603  # runs the given tool
    merge_recordings(str(prefix), out)
    return [line.split("\t") for line in out.read_text().splitlines()]


def total_calls(recording: list[list[str]]) -> int:
    """The calls of `recording`."""
    return sum(int(calls) for _kind, calls, _text, _facts in recording)


def main() -> None:
    """Exits nonzero when a recording misses a query or a kind, differs from the other, or counts a query wrongly."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool")
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("--queries", type=int, default=400)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        work = pathlib.Path(directory)
        corpus = work / "corpus.tsv"
        lines = QUERIES_OF_EVERY_KIND.splitlines(keepends=True)
        lines += args.corpus.read_text().splitlines(keepends=True)[: args.queries]
        corpus.write_text("".join(lines))
        first = record(args.tool, corpus, work / "first.tsv", args.threads)
        second = record(args.tool, work / "first.tsv", work / "second.tsv", args.threads)
    asked = 3 + args.threads
    failures = []
    if total_calls(first) != asked * len(lines):
        failures.append(f"the first recording has {total_calls(first)} calls, not {asked} per input query")
    if missing := set(KINDS) - {kind for kind, _calls, _text, _facts in first}:
        failures.append(f"the first recording has no {', '.join(sorted(missing))} query")
    if [(kind, text, facts) for kind, _calls, text, facts in first] != [
        (kind, text, facts) for kind, _calls, text, facts in second
    ]:
        failures.append(f"the second recording has {len(second)} queries, not the first's {len(first)} in order")
    for index, (kind, calls, _text, _facts) in enumerate(second):
        if int(calls) != asked:
            failures.append(f"line {index + 1}: {kind} counted {calls} times")
    for failure in failures[:10]:
        print(failure)
    if not first or failures:
        sys.exit(f"{len(failures)} failures in {len(first)} recorded queries")
    print(f"{len(second)} queries recorded and counted")


if __name__ == "__main__":
    main()
