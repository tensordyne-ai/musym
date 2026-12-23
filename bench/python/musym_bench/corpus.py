# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Reads, writes and merges musym-bench corpora, one query per line, and tokenizes queries (bench/TOOLS.md, Corpus)."""

import pathlib
import re
from collections.abc import Iterable

FACT_SEPARATOR = "\x1f"
TOKEN = re.compile(r"\s*(\d+|[A-Za-z_][A-Za-z_0-9]*|\*\*|==|!=|<=|>=|[-+*/(),<>])")
# A query: kind, text and facts.
Query = tuple[str, str, list[str]]


def integers(*names: str) -> list[str]:
    """The facts that declare each of `names` an integer."""
    return [f"Contains({n}, Integers)" for n in names]


def tokenize(text: str) -> list[str] | None:
    """The tokens of `text` in musym's printed syntax and the core's, or None when a character is outside both."""
    tokens, position = [], 0
    while position < len(text.rstrip()):
        match = TOKEN.match(text, position)
        if not match:
            return None
        tokens.append(match[1])
        position = match.end()
    return tokens


def read_corpus(path: pathlib.Path) -> list[Query]:
    """The kind, text and facts of each query of a corpus, in file order."""
    rows = [line.split("\t") for line in path.read_text().splitlines()]
    return [(kind, text, facts.split(FACT_SEPARATOR) if facts else []) for kind, _calls, text, facts in rows]


def write_corpus(queries: Iterable[Query], path: pathlib.Path) -> int:
    """Writes each distinct (kind, text, facts) query once, in first-seen order, and returns how many it wrote.

    Each generated query has a calls column of 1.
    """
    seen = set()
    with path.open("w") as file:
        for kind, text, facts in queries:
            key = (kind, text, tuple(facts))
            if key in seen:
                continue
            seen.add(key)
            file.write("\t".join([kind, "1", text, FACT_SEPARATOR.join(facts)]) + "\n")
    return len(seen)


class RecordingError(ValueError):
    """Recordings cannot be merged because the prefix matches none or a line is malformed."""


def recorded_queries(recording: pathlib.Path) -> list[str]:
    """The lines of one recording, without a last line that a killed process left incomplete."""
    text = recording.read_text()
    queries = text.splitlines()
    if queries and not text.endswith("\n"):
        queries.pop()
    for number, query in enumerate(queries, 1):
        columns = query.split("\t")
        if len(columns) != 4 or not columns[1].isdigit():  # kind, calls, text, facts
            raise RecordingError(f"{recording}:{number}: not `kind calls text facts`")
    return queries


def merge_recordings(prefix: str, out: pathlib.Path) -> tuple[int, int]:
    """Merges the recorded `PREFIX.<pid>.tsv` files into one corpus: each query once, with its calls summed.

    Returns the query and recording counts. Raises RecordingError if the prefix matches none or a line of a query or
    count file is malformed.
    """
    calls: dict[str, int] = {}
    directory, name = pathlib.Path(prefix).parent, pathlib.Path(prefix).name
    recording_name = re.compile(re.escape(name) + r"\.[0-9]+\.tsv")
    recordings = sorted(path for path in directory.glob("*.tsv") if recording_name.fullmatch(path.name))
    if not recordings:
        raise RecordingError(f"no recording {prefix}.<pid>.tsv")
    for recording in recordings:
        queries = recorded_queries(recording)
        counts = [int(query.split("\t")[1]) for query in queries]
        # musym removes an earlier process's counts when it starts and moves complete counts into place at exit,
        # so an abnormal exit leaves no count file.
        count_file = recording.with_suffix(".calls")
        if count_file.exists():
            for number, line in enumerate(count_file.read_text().splitlines(), 1):
                columns = line.split("\t")
                if len(columns) != 2 or not all(column.isdigit() for column in columns):  # line, calls
                    raise RecordingError(f"{count_file}:{number}: not `line calls`")
                index, count = (int(column) for column in columns)
                if 1 <= index <= len(counts):
                    counts[index - 1] = count
        for query, count in zip(queries, counts, strict=True):
            kind, _calls, text, facts = query.split("\t")
            key = f"{kind}\t{text}\t{facts}"
            calls[key] = calls.get(key, 0) + count
    with out.open("w") as corpus:
        for key, count in calls.items():
            kind, text, facts = key.split("\t")
            corpus.write(f"{kind}\t{count}\t{text}\t{facts}\n")
    return len(calls), len(recordings)
