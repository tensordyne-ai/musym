# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Shared types and output routines for corpus ports, including source provenance, test cases and expression syntax.

A port translates another library's tests into queries and records the answers expected upstream. Each module under
`musym_bench.ports` defines a `Port` named `PORT` with the corpus name, upstream `Provenance`, and a function that
returns test cases in file order for a given checkout. Translators read the upstream source as text without importing
or running it. See “Ported corpora” in bench/CORPORA.md.
"""

import dataclasses
import hashlib
import pathlib
import re
from collections import Counter
from collections.abc import Callable

from musym_bench.answers import LITERAL, SIGN_RANGES
from musym_bench.corpus import FACT_SEPARATOR, tokenize


class PortError(ValueError):
    """A checkout without the pinned files, an upstream file the translator cannot read, or a rejected case."""


@dataclasses.dataclass(frozen=True)
class Provenance:
    """Where the upstream tests of a port come from, as corpora/THIRD_PARTY.md lists them."""

    project: str
    repository: str
    commit: str
    # Each upstream file the port reads or copies, by its path in the checkout, and the SHA-256 of its bytes.
    files: dict[str, str]
    spdx: str
    copyright: str
    # The licence and NOTICE files among `files`, which `port --update` copies to corpora/licenses/.
    licenses: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Query:
    """One corpus query and the upstream answer to it, in the syntax of an answer file (bench/TOOLS.md, Answers)."""

    kind: str
    text: str
    facts: tuple[str, ...]
    answer: str


@dataclasses.dataclass(frozen=True)
class Case:
    """An upstream test claim with its translated queries or the reason it was skipped."""

    file: str
    line: int
    test: str
    queries: tuple[Query, ...] = ()
    skipped: str = ""
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class Port:
    """A translator: the corpus it writes, the provenance of its input and the function that reads a checkout."""

    name: str
    provenance: Provenance
    cases: Callable[[pathlib.Path], list[Case]]


@dataclasses.dataclass
class Coverage:
    """What `write_port` found and wrote."""

    found: Counter[str] = dataclasses.field(default_factory=Counter)  # cases per upstream file
    translated: Counter[str] = dataclasses.field(default_factory=Counter)  # cases with queries, per upstream file
    skipped: Counter[tuple[str, str]] = dataclasses.field(default_factory=Counter)  # per (upstream file, reason)
    kinds: Counter[str] = dataclasses.field(default_factory=Counter)  # distinct queries per kind
    duplicates: int = 0
    skipped_cases: list[Case] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Op:
    """An operation of the corpus syntax: `+` and `*` of two or more operands, `-` of two, `neg` of one, or a function.

    The functions and their numbers of operands are those of `FUNCTIONS`.
    """

    name: str
    args: tuple["Expr", ...]


# An expression of the corpus syntax: an integer, a symbol or an operation.
type Expr = int | str | Op

# The functions of the core printer's syntax, which musym and its core parse, and their numbers of operands;
# None for one or more.
FUNCTIONS: dict[str, int | None] = {
    "floordiv": 2,
    "ceildiv": 2,
    "truncdiv": 2,
    "exactdiv": 2,
    "mod": 2,
    "min": None,
    "max": None,
    "abs": 1,
}
# The other operations of `Op`, and their numbers of operands; None for two or more.
OPERATORS: dict[str, int | None] = {"+": None, "*": None, "-": 2, "neg": 1}
# Names that a symbol of the corpus syntax cannot have: the functions and keywords of either syntax.
RESERVED = set(FUNCTIONS) | {"floor", "ceiling", "truncate", "Mod", "Min", "Max", "Abs", "True", "False", "Contains"}
KINDS = ("canon", "prove", "range", "sign")
# The skip reason of a simplification whose expected form prints as its expression: `simplification` gives no query.
UNCHANGED = "unchanged"
# The characters that separate the lines, columns and facts of a corpus file.
SEPARATORS = re.compile(f"[\t\n\r{FACT_SEPARATOR}]")


def is_atom(expr: Expr) -> bool:
    """Whether `expr` prints without an operator outside parentheses: a nonnegative literal, a symbol or a call."""
    if isinstance(expr, int):
        return expr >= 0
    return isinstance(expr, str) or expr.name in FUNCTIONS


def check_operands(expr: Op) -> None:
    """Fails with a PortError unless `expr` is a known operation with a number of operands it takes."""
    if expr.name not in FUNCTIONS and expr.name not in OPERATORS:
        raise PortError(f"no operation {expr.name!r}")
    arity = FUNCTIONS[expr.name] if expr.name in FUNCTIONS else OPERATORS[expr.name]
    least = 1 if expr.name in FUNCTIONS else 2
    if len(expr.args) < least if arity is None else len(expr.args) != arity:
        raise PortError(f"{expr.name} of {len(expr.args)} operands")


def text(expr: Expr) -> str:
    """`expr` in the core printer's syntax, without simplifying it: every operation of the tree is printed.

    A factor and an operand of a sum other than the first are parenthesized unless they are an atom or a product, so
    that the printed text parses back into the same tree: `x*(-3)`, `x - (y + 1)`. A PortError names an unknown
    operation, a wrong number of operands, a `bool`, or a symbol that is not a name or is a reserved one.
    """
    if isinstance(expr, bool) or not isinstance(expr, int | str | Op):
        raise PortError(f"not an expression: {expr!r}")
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, str):
        if not re.fullmatch(r"[A-Za-z_]\w*", expr) or expr in RESERVED:
            raise PortError(f"not a symbol name: {expr!r}")
        return expr
    check_operands(expr)
    args = expr.args
    if expr.name in FUNCTIONS:
        return f"{expr.name}({', '.join(text(arg) for arg in args)})"
    if expr.name == "neg":
        return "-" + (text(args[0]) if is_atom(args[0]) else f"({text(args[0])})")
    if expr.name == "*":
        return "*".join(operand(arg) for arg in args)
    return text(args[0]) + "".join(f" {expr.name} {operand(arg)}" for arg in args[1:])


def operand(expr: Expr) -> str:
    """`expr` as a factor or as a later operand of a sum: parenthesized unless it is an atom or a product."""
    product = isinstance(expr, Op) and expr.name == "*"
    return text(expr) if is_atom(expr) or product else f"({text(expr)})"


def simplification(before: str, after: str, facts: tuple[str, ...]) -> tuple[Query, ...]:
    """The queries of a simplification of `before` to `after` under `facts`, both printed with `text`.

    `prove before == after` with `True`, and `canon before` with `after`. A simplification whose two texts are equal
    claims nothing and gives no query; the port skips its case as `UNCHANGED`.
    """
    if before == after:
        return ()
    return (Query("prove", f"{before} == {after}", facts, "True"), Query("canon", before, facts, after))


def interval_facts(expr: str, low: int, high: int) -> list[str]:
    """The relations that say `low <= expr <= high`: `expr == low` when the two ends are equal."""
    return [f"{expr} == {low}"] if low == high else [f"{low} <= {expr}", f"{expr} <= {high}"]


def sha256(path: pathlib.Path) -> str:
    """The SHA-256 of the bytes of `path`."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_checkout(provenance: Provenance, checkout: pathlib.Path) -> None:
    """Fails with a PortError unless `checkout` holds each upstream file of `provenance` with its pinned bytes."""
    for path, digest in provenance.files.items():
        source = checkout / path
        if not source.is_file():
            raise PortError(f"{source}: no such file; check out {provenance.repository} at {provenance.commit}")
        if sha256(source) != digest:
            raise PortError(
                f"{source}: SHA-256 {sha256(source)} is not the pinned {digest} of {provenance.commit}; check out that"
                " commit, or pin the new commit and digests in the port's provenance"
            )


def range_error(answer: str) -> str:
    """Why `answer` is not a range `lo,hi`, or an empty string when it is one."""
    ends = answer.split(",")
    if len(ends) != 2 or not (LITERAL.fullmatch(ends[0]) or ends[0] == "-inf"):
        return "not lo,hi"
    if not (LITERAL.fullmatch(ends[1]) or ends[1] == "inf"):
        return "not lo,hi"
    if LITERAL.fullmatch(ends[0]) and LITERAL.fullmatch(ends[1]) and int(ends[0]) > int(ends[1]):
        return "lo above hi"
    return ""


def answer_error(kind: str, answer: str) -> str:
    """Why `answer` is not an upstream answer to a query of `kind`, or an empty string when it is one."""
    if kind == "prove":
        return "" if answer in ("True", "False", "Indeterminate") else "not True, False or Indeterminate"
    if kind == "sign":
        return "" if answer in SIGN_RANGES else "not a sign name"
    if kind == "range":
        return range_error(answer)
    return "" if tokenize(answer) else "not an expression of the corpus syntax"


def check_case(provenance: Provenance, case: Case) -> None:
    """Fails with a PortError naming the case unless it is well formed.

    A case names one of the upstream files of `provenance`, and has either queries or a skip reason. Each query has a
    known kind, a text and facts in the corpus syntax without a tab, line break or fact separator, and an upstream
    answer well formed for its kind. A `canon` query's upstream answer is not its own text (`simplification`).
    """
    where = f"{case.file}:{case.line} {case.test}"
    if case.file not in provenance.files:
        raise PortError(f"{where}: not a file of the port's provenance")
    if bool(case.queries) == bool(case.skipped):
        raise PortError(f"{where}: a case has either queries or a skip reason")
    for query in case.queries:
        if query.kind not in KINDS:
            raise PortError(f"{where}: no query kind {query.kind!r}")
        for field in (query.text, *query.facts, query.answer):
            if SEPARATORS.search(field):
                raise PortError(f"{where}: a tab, line break or fact separator in {field!r}")
        if not tokenize(query.text) or not all(tokenize(fact) for fact in query.facts):
            raise PortError(f"{where}: {query.kind} {query.text!r} or one of its facts is not in the corpus syntax")
        if error := answer_error(query.kind, query.answer):
            raise PortError(f"{where}: upstream answer {query.answer!r} to {query.kind} {query.text}: {error}")
        if query.kind == "canon" and query.answer == query.text:
            raise PortError(f"{where}: canon {query.text} with the upstream answer {query.answer}: an unchanged form")


def corpus_path(out: pathlib.Path, name: str) -> pathlib.Path:
    """Where `port` writes the corpus `name`."""
    return out / f"{name}.tsv"


def upstream_path(out: pathlib.Path, name: str) -> pathlib.Path:
    """Where `port` writes the upstream answers to the corpus `name`."""
    return out / f"{name}.upstream"


def write_port(port: Port, checkout: pathlib.Path, out: pathlib.Path) -> Coverage:
    """Writes `out/NAME.tsv` and `out/NAME.upstream` from the upstream files in `checkout`, and returns the coverage.

    Each distinct (kind, text, facts) query is written once, in first-seen order. A PortError, raised before anything
    is written, names a malformed case (`check_case`), or each query that two cases answer differently: the port must
    resolve such a conflict.
    """
    check_checkout(port.provenance, checkout)
    coverage = Coverage()
    answers: dict[tuple[str, str, tuple[str, ...]], tuple[str, Case]] = {}
    conflicts = []
    for case in port.cases(checkout):
        check_case(port.provenance, case)
        coverage.found[case.file] += 1
        if not case.queries:
            coverage.skipped[case.file, case.skipped] += 1
            coverage.skipped_cases.append(case)
            continue
        coverage.translated[case.file] += 1
        for query in case.queries:
            key = (query.kind, query.text, query.facts)
            if key not in answers:
                answers[key] = (query.answer, case)
                coverage.kinds[query.kind] += 1
                continue
            coverage.duplicates += 1
            first, first_case = answers[key]
            if first != query.answer:
                conflicts.append(
                    f"{query.kind} {query.text}: {first} ({first_case.file}:{first_case.line} {first_case.test}),"
                    f" {query.answer} ({case.file}:{case.line} {case.test})"
                )
    if conflicts:
        raise PortError("queries with two upstream answers:\n" + "\n".join(conflicts))
    out.mkdir(parents=True, exist_ok=True)
    with corpus_path(out, port.name).open("w") as corpus, upstream_path(out, port.name).open("w") as upstream:
        for (kind, query_text, facts), (answer, _case) in answers.items():
            corpus.write("\t".join([kind, "1", query_text, FACT_SEPARATOR.join(facts)]) + "\n")
            upstream.write(answer + "\n")
    return coverage


def license_path(directory: pathlib.Path, provenance: Provenance, upstream: str) -> pathlib.Path:
    """Where corpora/licenses/ holds the upstream licence or NOTICE file `upstream`: `<project>.<file name>`.

    The project is lowercased, and each run of characters other than letters, digits and `-` becomes one `-`.
    """
    project = re.sub(r"[^a-z0-9-]+", "-", provenance.project.lower()).strip("-")
    return directory / f"{project}.{pathlib.PurePosixPath(upstream).name}"


def coverage_lines(name: str, coverage: Coverage) -> list[str]:
    """The coverage of a port in lines of text: cases per upstream file, queries per kind and repeated queries."""
    lines = []
    for file, found in coverage.found.items():
        reasons = sorted(((n, reason) for (f, reason), n in coverage.skipped.items() if f == file), reverse=True)
        skipped = ", ".join(f"{reason} {n}" for n, reason in reasons)
        lines.append(
            f"{file}: {found} cases, {coverage.translated[file]} translated, {found - coverage.translated[file]}"
            f" skipped{': ' + skipped if skipped else ''}"
        )
    kinds = ", ".join(f"{kind} {n}" for kind, n in sorted(coverage.kinds.items()))
    lines.append(f"{name}: {sum(coverage.kinds.values())} queries ({kinds}), {coverage.duplicates} repeats left out")
    return lines
