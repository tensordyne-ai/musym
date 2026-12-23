# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Run musym-bench and record expected answers for regression tests."""

# ruff: noqa: T201  # prints how the expected answers changed

import lzma
import pathlib
import subprocess
import sys
import tempfile
from collections import Counter

from musym_bench.answers import (
    Answer,
    CorpusMismatchError,
    answers_path,
    classify,
    full_path,
    isolated_path,
    read_answers,
    write_answers,
)
from musym_bench.corpus import read_corpus
from musym_bench.ports import PORTS

ANSWERERS = ["musym-low", "musym-medium", "musym-high"]
# musym's core asked directly, without the public layer; not run by default.
CORE_ANSWERERS = ["musym-core-low", "musym-core-medium"]
# Arguments between `python -m` and the corpus path.
PYTHON_ANSWERERS = {
    "z3": ["musym_bench.z3_answers"],
    "torch": ["musym_bench.torch_answers"],
    "tvm": ["musym_bench.tvm_answers"],
    "tvm-z3": ["musym_bench.tvm_answers", "--z3"],
}
# The answerers with a second, full time (`--timing full`). z3's one time already covers every call and the facts.
FULL_TIMED = [*ANSWERERS, *CORE_ANSWERERS, "halide", "torch", "tvm", "tvm-z3"]
# The answerer that reads a ported corpus's upstream answers from corpora/NAME.upstream.xz.
UPSTREAM = "upstream"
# CMake and Python share the data next to the sources, so use the source tree or an editable install.
BENCH_DIR = pathlib.Path(__file__).resolve().parents[2]
CORPORA_DIR = BENCH_DIR / "corpora"
EXPECTED_DIR = BENCH_DIR / "expected"
KNOWN_CORPORA = ["e2e", "mlir", "torch", "fuzz", *PORTS]
# Default to available corpora unless internal/ requires the full set. In that case, skipping a missing file would
# silently drop its checks.
REQUIRE_CORPUS_DATA = (BENCH_DIR / "internal").is_dir()
CORPORA = [corpus for corpus in KNOWN_CORPORA if REQUIRE_CORPUS_DATA or (CORPORA_DIR / f"{corpus}.tsv.xz").exists()]


class ToolError(RuntimeError):
    """A failed musym-bench command, with the command and its output in the message."""


def run_tool(command: list[str]) -> None:
    """Runs a musym-bench command, and raises a ToolError with its output if it exits nonzero."""
    result = subprocess.run(command, check=False, capture_output=True, text=True)  # noqa: S603  # runs the given tool
    if result.returncode != 0:
        raise ToolError(f"{' '.join(command)} failed:\n{result.stdout}{result.stderr}")


def unpack(corpus: str, directory: pathlib.Path) -> pathlib.Path:
    """Unpack the corpus into `directory` and return its path. Raise ToolError if the archive is missing."""
    tsv = directory / f"{corpus}.tsv"
    compressed = CORPORA_DIR / f"{corpus}.tsv.xz"
    if not compressed.exists():
        raise ToolError(f"Missing {compressed}. Run `python -m musym_bench corpora` for generated and ported corpora.")
    tsv.write_bytes(lzma.decompress(compressed.read_bytes()))
    return tsv


def bless(tool: str, answerers: list[str], corpora: list[str]) -> None:
    """Updates expected/ with one answer per corpus line for each answerer and reports the changes."""
    with tempfile.TemporaryDirectory() as scratch:
        for corpus in corpora:
            tsv = unpack(corpus, pathlib.Path(scratch))
            for answerer in answerers:
                answers_file = pathlib.Path(scratch) / "answers"
                run_tool([tool, "answer", answerer, str(tsv), str(answers_file)])
                answers = read_answers(answers_file)
                path = EXPECTED_DIR / f"{corpus}.{answerer}.xz"
                if path.exists():
                    old = lzma.decompress(path.read_bytes()).decode().splitlines()
                    if len(old) != len(answers):
                        summary = f"skipped comparison (expected answers: {len(old)}, queries: {len(answers)})"
                    else:
                        changes: Counter = Counter()
                        for before, after in zip(old, answers, strict=True):
                            if before != after.text:
                                changes.update(classify(Answer(after.kind, 0, before), after))
                        summary = ", ".join(f"{name} {n}" for name, n in sorted(changes.items())) or "unchanged"
                    print(f"{corpus}, {answerer}: {summary}")
                EXPECTED_DIR.mkdir(exist_ok=True)
                text = "".join(f"{answer.text}\n" for answer in answers)
                path.write_bytes(lzma.compress(text.encode(), preset=9))


def write_upstream(corpus: str, tsv: pathlib.Path, out: pathlib.Path) -> bool:
    """Write the upstream answers from corpora/ to `out` with zero time per query.

    Return False without writing if the upstream file is absent. Raise CorpusMismatchError
    if the number of answers differs from the number of queries.
    """
    archive = CORPORA_DIR / f"{corpus}.upstream.xz"
    if not archive.exists():
        return False
    texts = lzma.decompress(archive.read_bytes()).decode().splitlines()
    kinds = [kind for kind, _text, _facts in read_corpus(tsv)]
    if len(texts) != len(kinds):
        raise CorpusMismatchError(f"{archive}: {len(texts)} upstream answers for {len(kinds)} queries")
    path = answers_path(out, corpus, UPSTREAM, normalized=False)
    answers = [Answer(kind, 0, text) for kind, text in zip(kinds, texts, strict=True)]
    write_answers(path, f"{UPSTREAM} {archive.name}", answers)
    return True


def run(tool: str, out: pathlib.Path, answerers: list[str], corpora: list[str], repeat: int) -> None:
    """Answers each corpus with each answerer and normalizes the answers.

    `upstream` skips corpora without a `.upstream.xz` file. The musym-bench answerers reset their
    reasoning state at each compile of `corpora/<corpus>.compiles`. Answerers with two timing modes write both files
    from the same passes.
    """
    out.mkdir(parents=True, exist_ok=True)
    for corpus in corpora:
        tsv = unpack(corpus, out)
        for answerer in answerers:
            answers = answers_path(out, corpus, answerer, normalized=False)
            if answerer == UPSTREAM:
                if write_upstream(corpus, tsv, out):
                    run_tool(
                        [tool, "normalize", str(answers), str(answers_path(out, corpus, answerer, normalized=True))]
                    )
                continue
            command = [tool, "answer", answerer, str(tsv), str(answers), "--repeat", str(repeat)]
            if (starts := CORPORA_DIR / f"{corpus}.compiles").exists():
                command += ["--compiles", str(starts)]
            if answerer in PYTHON_ANSWERERS:
                prefix = [sys.executable, "-m", *PYTHON_ANSWERERS[answerer]]
                command = [*prefix, str(tsv), str(answers), "--repeat", str(repeat)]
            if answerer in FULL_TIMED:
                command += ["--full-answers", str(full_path(out, corpus, answerer))]
            run_tool(command)
            if answerer in ANSWERERS or answerer in CORE_ANSWERERS:
                isolated = [tool, "answer", answerer, str(tsv), str(isolated_path(out, corpus, answerer)), "--isolated"]
                run_tool([*isolated, "--repeat", str(repeat)])
            run_tool([tool, "normalize", str(answers), str(answers_path(out, corpus, answerer, normalized=True))])
