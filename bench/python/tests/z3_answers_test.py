# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the z3 answerer on planted queries, its deadline and its `--repeat` check."""

import time

import pytest
from musym_bench import z3_answers

RLIMIT = 10_000_000


@pytest.mark.parametrize(
    ("kind", "query", "facts", "expected"),
    [
        ("prove", "x - y >= 1", ["x > y"], "True"),
        ("prove", "x <= y", ["x > y"], "False"),
        ("prove", "x <= z", ["x > y"], "Indeterminate"),
        ("range", "x - y", ["x > y"], "1,inf"),
        ("range", "mod(x, 8)", [], "0,7"),
        ("sign", "x - y", ["x > y"], "Positive"),
        ("canon", "x - x + 3", [], "3"),
        ("canon", "x + 1", [], "!unsupported"),
    ],
)
def test_answers(kind: str, query: str, facts: list[str], expected: str) -> None:
    """z3 answers a query, twice alike."""
    assert z3_answers.answer_repeatedly((kind, query, facts, RLIMIT, 30, 2))[0] == expected


def test_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query still running at the deadline is killed, `!timeout`, timed as the deadline and not asked again."""
    monkeypatch.setattr(z3_answers, "answer", lambda _job: time.sleep(60) or ("True", 1))
    start = time.monotonic()
    assert z3_answers.answer_repeatedly(("prove", "x <= x", [], RLIMIT, 0.2, 3)) == ("!timeout", 200_000_000)
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("repeat", ["0", "-1"])
def test_rejects_nonpositive_repeat(monkeypatch: pytest.MonkeyPatch, repeat: str) -> None:
    """A `--repeat` below 1 is a usage error, before any query is answered."""
    monkeypatch.setattr("sys.argv", ["z3_answers", "corpus.tsv", "answers", "--repeat", repeat])
    with pytest.raises(SystemExit) as exit_info:
        z3_answers.main()
    assert exit_info.value.code == 2
