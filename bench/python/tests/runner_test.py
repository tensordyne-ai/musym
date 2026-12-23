# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Check which benchmark runs produce each timing file."""

import lzma
import pathlib

import pytest
from musym_bench import runner


@pytest.mark.parametrize("name", [*runner.FULL_TIMED, "z3"])
def test_one_run_per_timing_pair(name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only isolated measurements require a separate answer command."""
    (tmp_path / "c.tsv.xz").write_bytes(lzma.compress(b"prove\t1\tx <= x\t\n"))
    monkeypatch.setattr(runner, "CORPORA_DIR", tmp_path)
    commands: list[list[str]] = []
    monkeypatch.setattr(runner, "run_tool", commands.append)
    runner.run("tool", tmp_path, [name], ["c"], 3)
    calls = [cmd for cmd in commands if cmd[1] != "normalize" and "--isolated" not in cmd]
    assert len(calls) == 1
    command = calls[0]
    assert str(tmp_path / f"c.{name}.answers") in command
    assert command[command.index("--repeat") + 1] == "3"
    if name == "z3":
        assert "--full-answers" not in command
    else:
        assert command[command.index("--full-answers") + 1] == str(tmp_path / f"c.{name}.full.answers")
    isolated = [cmd for cmd in commands if "--isolated" in cmd]
    assert len(isolated) == int(name.startswith("musym-"))
    assert all("--full-answers" not in cmd for cmd in isolated)


def test_bless_reports_a_changed_line_count_without_comparing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the counts differ, bless reports both counts and replaces the expected answers without comparing them."""
    (tmp_path / "c.tsv.xz").write_bytes(lzma.compress(b"prove\t1\tx <= x\t\nprove\t1\tx < x\t\n"))
    expected = tmp_path / "expected"
    expected.mkdir()
    (expected / "c.musym-high.xz").write_bytes(lzma.compress(b"True\n"))
    monkeypatch.setattr(runner, "CORPORA_DIR", tmp_path)
    monkeypatch.setattr(runner, "EXPECTED_DIR", expected)

    def answer(command: list[str]) -> None:
        pathlib.Path(command[4]).write_text("1\tprove\t5\tTrue\n2\tprove\t5\tFalse\n")

    monkeypatch.setattr(runner, "run_tool", answer)
    runner.bless("tool", ["musym-high"], ["c"])
    assert capsys.readouterr().out == "c, musym-high: skipped comparison (expected answers: 1, queries: 2)\n"
    assert lzma.decompress((expected / "c.musym-high.xz").read_bytes()) == b"True\nFalse\n"
