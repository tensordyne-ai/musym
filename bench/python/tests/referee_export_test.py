# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the referee's per-claim export on a small planted corpus, through the command line."""

import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any

# kind, query, facts, baseline answer, other normalized answer, other printed answer.
CASES = [
    ("range", "x", "5 <= x\x1fx <= 12", "0,10", "5,15", "5,15"),
    ("prove", "x >= 0", "0 <= x", "Indeterminate", "True", "True"),
    ("canon", "x", "", "x", "x + 0", "mystery(x)"),
    ("prove", "x >= 0", "", "Indeterminate", "Indeterminate", "Indeterminate"),
    ("prove", "x >= 0", "0 <= x", "Indeterminate", "True", "False"),
    ("range", "x", "0 <= x\x1fx <= 3", "0,3", "0,3", "0,3"),
]


def test_jsonl_export(tmp_path: pathlib.Path) -> None:
    """Exported claims keep their identity, printed text and verdict, and `referee` exits with 1 when one is invalid.

    The planted answers cover both sides of a conflict, sampling, syntax the referee does not read and printed answers.
    """
    # Dots in corpus and answerer names must survive extraction from filenames.
    corpus = tmp_path / "tiny.corpus.tsv"
    baseline = tmp_path / "tiny.corpus.base.engine.normalized"
    other = tmp_path / "tiny.corpus.other.engine.normalized"
    output = tmp_path / "verdicts.jsonl"
    corpus.write_text("".join(f"{kind}\t1\t{query}\t{facts}\n" for kind, query, facts, *_ in CASES))
    for path, column in ((baseline, 3), (other, 4), (other.with_suffix(".answers"), 5)):
        path.write_text("".join(f"{line}\t{case[0]}\t1\t{case[column]}\n" for line, case in enumerate(CASES, 1)))
    command = [sys.executable, "-m", "musym_bench", "referee", str(corpus), str(baseline), str(other)]

    def run(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603  # this package's command line on local files
            [*command, "--jobs", "1", *extra], check=False, capture_output=True, text=True
        )

    def exported(result: subprocess.CompletedProcess[str]) -> list[dict[str, Any]]:
        """The exported claims, after checking that `result` exits with 1 exactly when one of them is invalid."""
        records = [json.loads(line) for line in output.read_text().splitlines()]
        invalid = sum(row["verdict"] == "invalid" for row in records)
        assert result.stderr == (f"invalid claims: {invalid}\n" if invalid else "")
        assert result.returncode == (1 if invalid else 0)
        return records

    printed = run().stdout
    result = run("--jsonl", str(output))
    assert result.stdout == printed
    records = exported(result)
    assert [(row["line"], row["answerer"], row["answer"], row["verdict"]) for row in records] == [
        (1, "other.engine", "5,15", "valid"),
        (1, "base.engine", "0,10", "invalid"),
        (2, "other.engine", "True", "valid"),
        (3, "other.engine", "mystery(x)", "unsupported"),
        (5, "other.engine", "False", "invalid"),
    ]
    for row in records:
        assert row["corpus"] == "tiny.corpus"
        assert row["corpus_sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
        assert row["kind"] == CASES[row["line"] - 1][0]
        assert row["rlimit"] == 10_000_000
        assert row["comparison"].startswith("baseline:" if row["answerer"] == "base.engine" else "other:")

    sampled = exported(run("--every", "1", "--jsonl", str(output)))
    assert len(sampled) == 7
    assert sampled[4]["verdict"] == "nothing claimed"
    assert sampled[4]["comparison"].startswith("other, sampled:")

    limited = exported(run("--rlimit", "1", "--jsonl", str(output)))
    assert "unknown" in {row["verdict"] for row in limited}
    assert all(row["rlimit"] == 1 for row in limited)
