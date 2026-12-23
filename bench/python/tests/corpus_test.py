# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the merge of musym's recordings on planted files."""

import pathlib

import pytest
from musym_bench.corpus import RecordingError, merge_recordings


def merged(directory: pathlib.Path) -> list[str]:
    """The lines of the corpus merged from the recordings `directory/r.<pid>.tsv`."""
    out = directory / "corpus.tsv"
    merge_recordings(str(directory / "r"), out)
    return out.read_text().splitlines()


def test_merge_sums_calls(tmp_path: pathlib.Path) -> None:
    """Merge sums calls across processes, treating missing counts as one call per query."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\nprove\t1\tx <= y\tx < y\n")
    (tmp_path / "r.1.calls").write_text("1\t5\n2\t2\n")
    (tmp_path / "r.2.tsv").write_text("canon\t1\tx\t\n")
    assert merged(tmp_path) == ["canon\t6\tx\t", "prove\t2\tx <= y\tx < y"]


def test_merge_drops_incomplete_last_line(tmp_path: pathlib.Path) -> None:
    """Merge drops an incomplete last line left by a killed process."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\nprove\t1\tx <")
    assert merged(tmp_path) == ["canon\t1\tx\t"]


def test_merge_ignores_counts_of_unknown_lines(tmp_path: pathlib.Path) -> None:
    """Merge ignores counts whose 1-based line numbers fall outside the recording."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\ncanon\t1\ty\t\n")
    (tmp_path / "r.1.calls").write_text("0\t9\n1\t3\n3\t9\n")
    assert merged(tmp_path) == ["canon\t3\tx\t", "canon\t1\ty\t"]


def test_merge_skips_recordings_of_longer_prefixes(tmp_path: pathlib.Path) -> None:
    """Merge of prefix `r` skips `r.2.<pid>.tsv`, a recording of prefix `r.2`."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\n")
    (tmp_path / "r.2.7.tsv").write_text("canon\t1\ty\t\n")
    assert merged(tmp_path) == ["canon\t1\tx\t"]


def test_merge_reads_prefix_literally(tmp_path: pathlib.Path) -> None:
    """Merge matches a prefix with glob characters as a literal file name."""
    (tmp_path / "r[1].4.tsv").write_text("canon\t1\tx\t\n")
    (tmp_path / "r1.5.tsv").write_text("canon\t1\ty\t\n")
    out = tmp_path / "corpus.tsv"
    merge_recordings(str(tmp_path / "r[1]"), out)
    assert out.read_text().splitlines() == ["canon\t1\tx\t"]


def test_merge_fails_without_recordings(tmp_path: pathlib.Path) -> None:
    """Merge raises an error when the prefix does not match any recordings."""
    with pytest.raises(RecordingError, match="no recording"):
        merged(tmp_path)


def test_merge_names_malformed_line(tmp_path: pathlib.Path) -> None:
    """A complete line that is not a query fails with its file and line number."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\nnot a query\n")
    with pytest.raises(RecordingError, match=r"r\.1\.tsv:2"):
        merged(tmp_path)


def test_merge_names_malformed_count_line(tmp_path: pathlib.Path) -> None:
    """A count line that is not two numbers fails with its file and line number."""
    (tmp_path / "r.1.tsv").write_text("canon\t1\tx\t\ncanon\t1\ty\t\n")
    (tmp_path / "r.1.calls").write_text("1\t3\n2\t\n")
    with pytest.raises(RecordingError, match=r"r\.1\.calls:2"):
        merged(tmp_path)
