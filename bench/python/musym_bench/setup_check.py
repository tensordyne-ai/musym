# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Checks how musym-bench records shared setup times.

usage: python -m musym_bench.setup_check TOOL

The corpus has two fact lists and two compiles. Each answer must identify the shared setups it uses and the query
whose time includes each setup. Each query's time must cover its assigned setup times. `normalize` must preserve
all setup entries.
"""

# ruff: noqa: T201  # a test that prints why it fails

import argparse
import pathlib
import subprocess
import sys
import tempfile

from musym_bench.answers import Answer, read_answers
from musym_bench.corpus import write_corpus

FACTS, OTHER_FACTS = ["0 <= x", "x <= 8"], ["1 <= y"]
# Query 1 parses the facts but fails to parse its expression. Query 2 first prepares those facts.
# Query 5 starts the second compile and prepares them again.
QUERIES = [
    ("canon", "x +", FACTS),
    ("prove", "x <= 9", FACTS),
    ("range", "x", FACTS),
    ("sign", "y", OTHER_FACTS),
    ("canon", "x + x", FACTS),
    ("range", "2*x", FACTS),
]
COMPILES = "1\n5\n"
# Expected line numbers for shared parsing and preparation, in query order.
PARSE, PREPARE = [None, 1, 1, 4, 1, 1], [None, 2, 2, 4, 5, 5]


def payers(answers: list[Answer], kind: str) -> list[int | None]:
    """For each answer, return the line that includes the setup time for `kind`, or None if absent."""
    return [next((setup.payer for setup in answer.setups if setup.kind == kind), None) for answer in answers]


def check_pair(calls: list[Answer], full: list[Answer]) -> list[str]:
    """Both files must agree on answers and preparation. Only full times include parsing."""
    errors = []
    for line, (call, complete) in enumerate(zip(calls, full, strict=True), 1):
        if (call.kind, call.text) != (complete.kind, complete.text):
            errors.append(f"line {line} differs between timing modes")
        if call.nanoseconds > complete.nanoseconds:
            errors.append(f"line {line} has a shorter full time than call time")
        if call.setups != tuple(setup for setup in complete.setups if setup.kind == "prepare"):
            errors.append(f"line {line} has different preparation times")
    return errors


def failures(tool: str, work: pathlib.Path, answerer: str, options: list[str]) -> list[str]:
    """List setup errors for this answerer and option combination."""
    raw, normalized = work / "answers", work / "normalized"
    command = [tool, "answer", answerer, str(work / "corpus.tsv"), str(raw), "--repeat", "2", *options]
    paired = "full" not in options
    full = work / "full.answers"
    if paired:
        command += ["--full-answers", str(full)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)  # noqa: S603  # runs the given tool
    subprocess.run([tool, "normalize", str(raw), str(normalized)], check=True)  # noqa: S603  # runs the given tool
    answers = read_answers(raw)
    errors = []
    no_shared_setup = [None] * len(QUERIES)
    # The core parses the facts of every query, so its queries share no parsing.
    parse = no_shared_setup if answerer.startswith("musym-core") else PARSE
    if paired:
        complete = read_answers(full)
        errors.extend(check_pair(answers, complete))
        if payers(complete, "parse") != parse:
            errors.append("incorrect parse entries in paired full times")
        parse = no_shared_setup
    prepare = no_shared_setup if "--isolated" in options else PREPARE
    for kind, expected in (("parse", parse), ("prepare", prepare)):
        if payers(answers, kind) != expected:
            errors.append(f"{kind} setup lines {payers(answers, kind)}, expected {expected}")
    setups = {setup for answer in answers for setup in answer.setups}
    for line, answer in enumerate(answers, 1):
        paid = sum(setup.nanoseconds for setup in setups if setup.payer == line)
        if answer.nanoseconds < paid:
            errors.append(f"line {line} took {answer.nanoseconds} ns but its setup took {paid} ns")
    if any(setup.nanoseconds <= 0 for setup in setups):
        errors.append("setup time must be positive")
    if [answer.setups for answer in read_answers(normalized)] != [answer.setups for answer in answers]:
        errors.append("normalize changed the setups")
    return [f"{' '.join([answerer, *options])}: {failure}" for failure in errors]


def main() -> None:
    """Exits nonzero when an answer file charges a setup to the wrong query."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool")
    args = parser.parse_args()
    errors = []
    with tempfile.TemporaryDirectory() as directory:
        work = pathlib.Path(directory)
        write_corpus(QUERIES, work / "corpus.tsv")
        (work / "compiles").write_text(COMPILES)
        retained = ["--compiles", str(work / "compiles")]
        for answerer in ("musym-low", "musym-core-low"):
            for options in (
                retained,
                [*retained, "--timing", "full"],
                ["--isolated"],
                ["--isolated", "--timing", "full"],
            ):
                errors += failures(args.tool, work, answerer, options)
    for failure in errors:
        print(failure)
    if errors:
        sys.exit(f"{len(errors)} failures")
    print("every setup is charged to its first query")


if __name__ == "__main__":
    main()
