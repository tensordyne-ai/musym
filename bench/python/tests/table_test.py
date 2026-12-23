# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the report on planted answers: shortfalls, the pairwise table and `--invalid`."""

import json
import pathlib
from collections import Counter

import pytest
from musym_bench.answers import Answer, CorpusMismatchError, Setup, total_time, write_answers
from musym_bench.table import falls_short, is_decisive, print_table, print_time, shortfalls

# Answers of two answerers to one corpus: kind, answer of A, answer of B.
ANSWERS = [
    ("prove", "True", "Indeterminate"),
    ("range", "0,10", "0,5"),
    ("range", "0,10", "5,15"),
    ("canon", "3", "x"),
]


@pytest.mark.parametrize(
    ("kind", "texts", "expected"),
    [
        pytest.param("prove", ["True", "Indeterminate", "!unsupported"], [False, True, True], id="a decided proof"),
        pytest.param("prove", ["Indeterminate", "Indeterminate"], [False, False], id="no decided proof"),
        pytest.param("canon", ["5", "x + 1", "!unsupported"], [False, True, True], id="a literal fold"),
        pytest.param("prove", ["True", "True", "Indeterminate"], [False, False, True], id="two answers decide alike"),
        pytest.param("prove", ["True", "False", "Indeterminate"], [True, True, True], id="conflicting proofs"),
        pytest.param("canon", ["1", "2", "x"], [True, True, True], id="conflicting folds"),
        pytest.param("range", ["0,5", "10,20"], [True, True], id="disjoint ranges"),
        pytest.param("range", ["0,10", "0,12"], [False, True], id="a tighter range"),
        pytest.param("range", ["0,10", "5,15", "-inf,inf"], [True, True, True], id="ranges each tighter at one end"),
        pytest.param("sign", ["NonNegative", "Positive"], [True, False], id="a tighter sign"),
        pytest.param("range", ["!unsupported", "0,1"], [True, False], id="an unanswered range"),
        pytest.param("range", ["!unsupported", "!error"], [False, False], id="no range answered"),
        pytest.param("prove", ["Indeterminate", "!unsupported"], [False, False], id="unanswered ties Indeterminate"),
        pytest.param("canon", ["x + 1", "!unsupported"], [False, False], id="unanswered ties a non-literal form"),
        pytest.param("range", ["-inf,inf", "!unsupported"], [False, False], id="unanswered ties an unbounded range"),
    ],
)
def test_falls_short(kind: str, texts: list[str], expected: list[bool]) -> None:
    """Each answer to one query falls short of the best one, or does not."""
    assert falls_short(kind, [Answer(kind, 0, text) for text in texts]) == expected


@pytest.mark.parametrize(
    ("kind", "decisive", "others"),
    [
        ("prove", ["True", "False"], ["Indeterminate", "!unsupported", "!timeout", "!invalid"]),
        ("canon", ["5", "-3"], ["x + 1", "!unrepresentable"]),
        ("range", ["0,5", "-inf,5", "0,inf"], ["-inf,inf", "!unsupported"]),
        ("sign", ["Zero", "NonNegative"], ["Indeterminate", "!error"]),
    ],
)
def test_is_decisive(kind: str, decisive: list[str], others: list[str]) -> None:
    """Missing answers and answers that narrow nothing are not decisive."""
    assert all(is_decisive(Answer(kind, 0, text)) for text in decisive)
    assert not any(is_decisive(Answer(kind, 0, text)) for text in others)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("prove", (1, 1, Counter(B=1), Counter(A=1))),
        ("range", (2, 2, Counter(A=2, B=1), Counter(B=1))),
        ("canon", (1, 1, Counter(B=1), Counter(A=1))),
    ],
)
def test_shortfalls(kind: str, expected: tuple[int, int, Counter, Counter]) -> None:
    """The queries of each kind, its shortfalls, the misses per answerer and the unique best answers."""
    answers = {
        "A": [Answer(kind, 0, a) for kind, a, _b in ANSWERS],
        "B": [Answer(kind, 0, b) for kind, _a, b in ANSWERS],
    }
    assert shortfalls(kind, answers) == expected


def report(out: pathlib.Path, invalid: set[tuple[str, str, int]], capsys: pytest.CaptureFixture[str]) -> str:
    """The report of the planted answers, with the answers in `invalid` known to be invalid."""
    for column, name in ((1, "A"), (2, "B")):
        lines = [f"{line}\t{row[0]}\t1\t{row[column]}\n" for line, row in enumerate(ANSWERS, 1)]
        (out / f"c.{name}.normalized").write_text("# planted\n" + "".join(lines))
    print_table(out, ["A", "B"], ["c"], invalid)
    return capsys.readouterr().out


def rows(text: str, label: str) -> dict[str, list[str]]:
    """The rows of the Markdown table whose label column is `label`, by their first cell."""
    lines = text.splitlines()
    start = lines.index(next(line for line in lines if line.startswith(f"| {label} |")))
    table = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        table[cells[0]] = cells[1:]
    return table


def test_pairwise_table(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each row of the pairwise table counts the queries its answerer answers more strongly than the column's."""
    text = report(tmp_path, set(), capsys)
    assert rows(text, "c: proofs decided") == {"A": ["-", "1"], "B": ["0", "-"]}
    assert rows(text, "c: ranges") == {"A": ["-", "0"], "B": ["1", "-"]}
    assert rows(text, "c: literal folds") == {"A": ["-", "1"], "B": ["0", "-"]}
    assert "Tighter at one end and looser at the other: A/B 1." in text


def test_time_table(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The time table names its values measured query times and says what each library's time covers."""
    text = report(tmp_path, set(), capsys)
    assert rows(text, "measured query time, answerer / A") == {"B": ["0.00 / 0.00 s, 1.0x faster"]}
    assert "Measured query time, not complete engine time" in text


def write_proof_answers(out: pathlib.Path, name: str, suffix: str, nanoseconds: int, texts: list[str]) -> None:
    """Writes `texts` as the proof answers of `name` to corpus `c`, each with the same time."""
    lines = [f"{line}\tprove\t{nanoseconds}\t{text}\n" for line, text in enumerate(texts, 1)]
    (out / f"c.{name}.{suffix}").write_text("# planted\n" + "".join(lines))


def test_full_time_table(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Sum full times over queries both answered. Use measured times for z3 only."""
    # B leaves the second query unanswered, so only the first counts. z3 has only one timing mode.
    answers = {"A": ["True", "True"], "B": ["True", "!unsupported"], "z3": ["True", "True"], "torch": ["True", "True"]}
    for name, texts in answers.items():
        write_proof_answers(tmp_path, name, "normalized", 1_000_000_000, texts)
        write_proof_answers(tmp_path, name, "answers", 1_000_000_000, texts)
    write_proof_answers(tmp_path, "A", "full.answers", 2_000_000_000, answers["A"])
    write_proof_answers(tmp_path, "B", "full.answers", 8_000_000_000, answers["B"])
    print_table(tmp_path, list(answers), ["c"], set())
    text = capsys.readouterr().out
    assert rows(text, "full query time, answerer / A") == {
        "B": ["8.00 / 2.00 s, 4.0x slower"],
        "torch": ["-"],
        "z3": ["2.00 / 4.00 s, 2.0x faster"],
    }
    assert "Full query time (`--timing full`)" in text
    pairs = json.loads((tmp_path / "summary.json").read_text())["pairs"]
    assert "nanoseconds_full" not in pairs["c/torch"]
    assert pairs["c/B"]["nanoseconds"] == {"baseline": 1_000_000_000, "other": 1_000_000_000}
    assert pairs["c/B"]["nanoseconds_full"] == {"baseline": 2_000_000_000, "other": 8_000_000_000}


def test_missing_full_baseline(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing baseline file must not turn a full comparison into a mixed one."""
    for name in ("halide", "musym-low"):
        for suffix in ("normalized", "answers"):
            write_proof_answers(tmp_path, name, suffix, 10, ["True"])
    write_proof_answers(tmp_path, "musym-low", "full.answers", 20, ["True"])
    print_table(tmp_path, ["halide", "musym-low"], ["c"], set())
    assert "full query time" not in capsys.readouterr().out
    assert "nanoseconds_full" not in (tmp_path / "summary.json").read_text()


# Three queries with one fact list. The first pays 100 ns to parse and prepare the facts. After a reset, the third pays
# 40 ns to prepare them again.
PARSE, PREPARE, PREPARE_AFTER_RESET = Setup("parse", 1, 30), Setup("prepare", 1, 70), Setup("prepare", 3, 40)
SHARED = [
    Answer("prove", 107, "True", (PARSE, PREPARE)),
    Answer("range", 5, "0,1", (PARSE, PREPARE)),
    Answer("prove", 43, "True", (PARSE, PREPARE_AFTER_RESET)),
]


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        pytest.param([0, 1, 2], 107 + 5 + 43, id="every payer is chosen"),
        pytest.param([1], 30 + 70 + 5, id="the payer is not chosen"),
        pytest.param([1, 2], 30 + 70 + 5 + 43, id="two queries share a setup that neither pays"),
        pytest.param([], 0, id="no query needs the setup"),
    ],
)
def test_total_time(chosen: list[int], expected: int) -> None:
    """Each setup counts once when a chosen query uses it, whichever query pays for it."""
    assert total_time(SHARED, chosen) == expected


def test_setup_of_an_unanswered_query(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Both tables include shared setup for each answerer even when the comparison excludes the original query."""
    # Each side pays 100 ns of setup with a query that the other leaves unanswered. Both answer the third.
    texts = {"A": ["True", "!unsupported", "True"], "B": ["!unsupported", "True", "True"]}
    for name, payer in (("A", 1), ("B", 2)):
        setups = (Setup("prepare", payer, 100),)
        answers = [Answer("prove", 105 if i == payer else 5, text, setups) for i, text in enumerate(texts[name], 1)]
        for suffix in ("normalized", "answers", "full.answers"):
            write_answers(tmp_path / f"c.{name}.{suffix}", "planted", answers)
    print_table(tmp_path, ["A", "B"], ["c"], set())
    capsys.readouterr()
    pair = json.loads((tmp_path / "summary.json").read_text())["pairs"]["c/B"]
    assert pair["nanoseconds"] == pair["nanoseconds_full"] == {"baseline": 105, "other": 105}


def test_no_full_time_table_without_full_times(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A run without full times prints no full time table and records none."""
    text = report(tmp_path, set(), capsys)
    assert "full query time" not in text
    assert "nanoseconds_full" not in (tmp_path / "summary.json").read_text()


def test_full_times_of_other_answers(tmp_path: pathlib.Path) -> None:
    """Reject full timings when the full and measured files contain different answers."""
    for name in ("A", "B"):
        write_proof_answers(tmp_path, name, "normalized", 1, ["True"])
        write_proof_answers(tmp_path, name, "answers", 1, ["True"])
    write_proof_answers(tmp_path, "B", "full.answers", 2, ["False"])
    with pytest.raises(CorpusMismatchError):
        print_table(tmp_path, ["A", "B"], ["c"], set())


def test_time_table_untimed_baseline(capsys: pytest.CaptureFixture[str]) -> None:
    """Every answerer shows `-` against a baseline whose answers record no time, such as `upstream`."""
    data = {"c": {"A": [Answer("prove", 0, "True")], "B": [Answer("prove", 5, "True")]}}
    pairs = {("c", "A", "B"): (Counter(), {"baseline": 0, "other": 5})}
    print_time(data, pairs, ["A", "B"], ["c"])
    assert rows(capsys.readouterr().out, "measured query time, answerer / A") == {"B": ["-"]}


def test_invalid_answers(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An answer `--invalid` names counts as unanswered."""
    # Line 2 is B's tighter range; once invalid, A answers that query best.
    text = report(tmp_path, {("c", "B", 2)}, capsys)
    assert rows(text, "ranges") == {"shortfall / all": ["2 / 2"], "A": ["**1** (1)"], "B": ["2 (0)"]}
    assert rows(text, "unanswered") == {"A": ["0"], "B": ["1 (1 invalid)"]}


def test_unanswered_reasons(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The unanswered count names the forms that `normalize` cannot represent: the answerer did answer those."""
    for name, form in (("A", "x"), ("B", "!unrepresentable"), ("C", "!unsupported")):
        (tmp_path / f"c.{name}.normalized").write_text(f"# planted\n1\tcanon\t1\t{form}\n")
    print_table(tmp_path, ["A", "B", "C"], ["c"], set())
    unanswered = rows(capsys.readouterr().out, "unanswered")
    assert unanswered == {"A": ["0"], "B": ["1 (1 not representable)"], "C": ["1"]}
