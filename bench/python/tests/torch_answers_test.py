# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Timing tests for the optional PyTorch answerer."""

import pathlib
import subprocess
import sys
from unittest.mock import patch

import pytest
from musym_bench.answers import Answer, Setup, total_time

pytest.importorskip("torch")
torch_answers = pytest.importorskip("musym_bench.torch_answers")


def test_fastest_setup_and_query_in_different_passes() -> None:
    """Including the first query adds only its fastest reasoning time."""
    queries = [(0, "prove", "x == x"), (1, "prove", "y == y")]
    results = [torch_answers.TimedAnswer("True", ns, ns) for ns in (1, 5, 100, 5)]
    with (
        patch.object(torch_answers, "time") as clock,
        patch.object(torch_answers, "prepare"),
        patch.object(torch_answers, "answer", side_effect=results) as answer,
    ):
        clock.perf_counter_ns.side_effect = [0, 100, 100, 110]
        group, setup, changed = torch_answers.answer_group(([], queries, 2))
    assert answer.call_count == 4
    assert changed == 0
    assert setup == Setup("prepare", 1, 10)
    assert [result.call_ns for _, result in group] == [1, 5]
    answers = [Answer("prove", result.full_ns, result.text, (setup,)) for _, result in group]
    assert total_time(answers, [1]) == 15
    assert total_time(answers, [0, 1]) == 16


def test_canonical_fold_timed_only_in_full() -> None:
    """One simplify and one fold per pass. The fastest call and full times come from different passes."""
    with (
        patch.object(torch_answers, "time") as clock,
        patch.object(torch_answers, "prepare") as prepare,
        patch.object(torch_answers, "ask") as ask,
        patch.object(torch_answers, "folded") as fold,
        patch.object(torch_answers, "render", return_value="1"),
    ):
        prepare.return_value.query.return_value = (1, {})
        # Setup takes 10 then 20 ns. The call takes 1 then 5 ns, or 100 then 10 ns including the fold.
        clock.perf_counter_ns.side_effect = [0, 10, 10, 11, 110, 110, 130, 130, 135, 140]
        group, setup, changed = torch_answers.answer_group(([], [(3, "canon", "1")], 2))
    assert ask.call_count == fold.call_count == prepare.call_count == 2
    assert changed == 0
    assert setup == Setup("prepare", 4, 10)
    assert group == [(3, torch_answers.TimedAnswer("1", 1, 20))]


def test_exits_on_worker_crash(tmp_path: pathlib.Path) -> None:
    """If a worker crashes, the command reports BrokenProcessPool and exits with an error."""
    corpus = tmp_path / "c.tsv"
    corpus.write_text("prove\t1\tx <= x\t\n")
    script = (
        "import multiprocessing, os, signal, sys\n"
        "from musym_bench import torch_answers\n"
        "def crash(job): os.kill(os.getpid(), signal.SIGKILL)\n"
        "multiprocessing.set_start_method('fork', force=True)\n"
        "torch_answers.answer_group = crash\n"
        f"sys.argv = ['torch_answers', {str(corpus)!r}, {str(tmp_path / 'answers')!r}]\n"
        "torch_answers.main()\n"
    )
    command = [sys.executable, "-c", script]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)  # noqa: S603  # this package
    assert result.returncode != 0
    assert "BrokenProcessPool" in result.stderr
