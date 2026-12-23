# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the framework of the ports on planted ports: printing, checks, registry, C++ reader, commands, registration."""

import dataclasses
import json
import lzma
import pathlib
import re
import shutil
import sys
from collections.abc import Callable

import pytest
from musym_bench import __main__ as command_line
from musym_bench import runner, table
from musym_bench.answers import CorpusMismatchError
from musym_bench.ports import PORTS, base, cpp, registry
from musym_bench.ports.base import Op

FILE = "tests.txt"


def planted_port(checkout: pathlib.Path, name: str = "planted-tests") -> base.Port:
    """A port of `checkout/tests.txt`, one `kind|text|answer` case per line, with its licence."""

    def cases(directory: pathlib.Path) -> list[base.Case]:
        rows = [line.split("|") for line in (directory / FILE).read_text().splitlines()]
        return [
            base.Case(FILE, number, "test", (base.Query(kind, text, ("0 <= x",), answer),))
            for number, (kind, text, answer) in enumerate(rows, 1)
        ]

    files = {path: base.sha256(checkout / path) for path in (FILE, "LICENSE")}
    provenance = base.Provenance("Planted Project", "https://example.org", "0" * 40, files, "MIT", "(c)", ("LICENSE",))
    return base.Port(name, provenance, cases)


def planted_checkout(directory: pathlib.Path, tests: str = "canon|x + 0|x\nrange|x|0,inf\n") -> pathlib.Path:
    """A planted checkout with `tests` as its test file and a licence."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FILE).write_text(tests)
    (directory / "LICENSE").write_text("planted licence\n")
    return directory


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Op("+", ("x", 1, Op("neg", ("y",)))), "x + 1 + (-y)"),
        (Op("*", ("x", Op("+", ("y", 1)), -2)), "x*(y + 1)*(-2)"),
        (Op("-", ("x", Op("-", ("y", "z")))), "x - (y - z)"),
        (Op("neg", (Op("*", ("x", 2)),)), "-(x*2)"),
        (Op("truncdiv", ("x", Op("exactdiv", ("y", 2)))), "truncdiv(x, exactdiv(y, 2))"),
        (Op("min", ("x",)), "min(x)"),
        (Op("max", ("x", Op("abs", ("y",)), 3)), "max(x, abs(y), 3)"),
    ],
)
def test_text(expr: base.Expr, expected: str) -> None:
    """Every operand of every operation is printed, in the core printer's syntax."""
    assert base.text(expr) == expected


@pytest.mark.parametrize(
    ("expr", "error"),
    [
        (True, "not an expression"),
        (1.5, "not an expression"),
        (Op("pow", ("x", 2)), "no operation"),
        (Op("mod", ("x", 2, 3)), "mod of 3 operands"),
        (Op("neg", ("x", "y")), "neg of 2 operands"),
        (Op("-", ("x", "y", "z")), "- of 3 operands"),
        (Op("+", ("x",)), r"\+ of 1 operands"),
        (Op("min", ()), "min of 0 operands"),
        ("floor", "not a symbol name"),
        ("x y", "not a symbol name"),
    ],
)
def test_text_rejects(expr: object, error: str) -> None:
    """An expression the corpus syntax cannot state is a PortError, not a text with an operand left out."""
    with pytest.raises(base.PortError, match=error):
        base.text(expr)  # ty: ignore[invalid-argument-type]


QUERY = base.Query("prove", "x <= y", ("0 <= x",), "True")


@pytest.mark.parametrize(
    ("case", "error"),
    [
        (base.Case("other.txt", 1, "t", (QUERY,)), "not a file of the port's provenance"),
        (base.Case(FILE, 1, "t"), "either queries or a skip reason"),
        (base.Case(FILE, 1, "t", (QUERY,), skipped="why"), "either queries or a skip reason"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, kind="bound"),)), "no query kind"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, text="x\t<= y"),)), "a tab, line break"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, facts=("0 <= x\n",)),)), "a tab, line break"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, facts=("0 <= x\x1fx <= 1",)),)), "fact separator"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, text="x <= y;"),)), "not in the corpus syntax"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, facts=("x ~ 1",)),)), "not in the corpus syntax"),
        (base.Case(FILE, 1, "t", (dataclasses.replace(QUERY, answer="true"),)), "not True, False or Indeterminate"),
        (base.Case(FILE, 1, "t", (base.Query("range", "x", (), "[0, 5]"),)), "not lo,hi"),
        (base.Case(FILE, 1, "t", (base.Query("range", "x", (), "0,x"),)), "not lo,hi"),
        (base.Case(FILE, 1, "t", (base.Query("range", "x", (), "inf,5"),)), "not lo,hi"),
        (base.Case(FILE, 1, "t", (base.Query("range", "x", (), "5,1"),)), "lo above hi"),
        (base.Case(FILE, 1, "t", (base.Query("canon", "x", (), ""),)), "not an expression"),
        (base.Case(FILE, 1, "t", (base.Query("canon", "x", (), "!unsupported"),)), "not an expression"),
        (base.Case(FILE, 1, "t", (base.Query("sign", "x", (), "Positiv"),)), "not a sign name"),
        (base.Case(FILE, 1, "t", (base.Query("canon", "x + 1", (), "x + 1"),)), "an unchanged form"),
    ],
)
def test_check_case_rejects(case: base.Case, error: str, tmp_path: pathlib.Path) -> None:
    """`write_port` fails on a malformed case, naming it, before it writes anything."""
    upstream = planted_checkout(tmp_path / "upstream")
    port = dataclasses.replace(planted_port(upstream), cases=lambda _checkout: [case])
    with pytest.raises(base.PortError, match=f"{case.file}:1 t: .*{error}"):
        base.write_port(port, upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "query",
    [
        base.Query("range", "x", (), "-inf,inf"),
        base.Query("range", "x", (), "-3,-3"),
        base.Query("sign", "x", (), "NonNegative"),
        base.Query("prove", "x == y", (), "Indeterminate"),
        base.Query("canon", "floordiv(x, 2)", ("Contains(x, Integers)",), "floordiv(x + 1, 2)"),
    ],
)
def test_check_case_accepts(query: base.Query) -> None:
    """Well-formed queries pass."""
    provenance = base.Provenance("p", "r", "c", {FILE: ""}, "MIT", "(c)", ())
    base.check_case(provenance, base.Case(FILE, 1, "t", (query,)))


def test_simplification() -> None:
    """Simplifications produce proof and canonicalization queries, even for symbols. Identical texts produce neither."""
    facts = ("x == 5",)
    assert base.simplification("x", "5", facts) == (
        base.Query("prove", "x == 5", facts, "True"),
        base.Query("canon", "x", facts, "5"),
    )
    assert base.simplification("x + 0", "x + 0", facts) == ()


def test_duplicates_keep_the_first_answer(tmp_path: pathlib.Path) -> None:
    """A query asked twice is written once."""
    upstream = planted_checkout(tmp_path / "upstream", "canon|x + 0|x\ncanon|x + 0|x\nrange|x|0,inf\n")
    coverage = base.write_port(planted_port(upstream), upstream, tmp_path)
    assert (tmp_path / "planted-tests.upstream").read_text() == "x\n0,inf\n"
    assert coverage.duplicates == 1


def test_conflicting_answers_fail(tmp_path: pathlib.Path) -> None:
    """Two cases that answer one query differently fail `write_port`, naming both, and nothing is written."""
    upstream = planted_checkout(tmp_path / "upstream", "canon|x + 0|x\nrange|x|0,inf\ncanon|x + 0|0\n")
    with pytest.raises(base.PortError, match=r"canon x \+ 0: x \(tests.txt:1 test\), 0 \(tests.txt:3 test\)"):
        base.write_port(planted_port(upstream), upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_registry(tmp_path: pathlib.Path) -> None:
    """The registry rejects duplicate corpus names and different licence texts that map to the same path."""
    upstream = planted_checkout(tmp_path)
    first = planted_port(upstream)
    with pytest.raises(ValueError, match="two ports write the corpus planted-tests"):
        registry([first, first])
    second = planted_port(upstream, "planted-rules")
    assert list(registry([first, second])) == ["planted-tests", "planted-rules"]  # one licence, the same bytes
    files = {**second.provenance.files, "LICENSE": "0" * 64}
    other = dataclasses.replace(second, provenance=dataclasses.replace(second.provenance, files=files))
    with pytest.raises(ValueError, match=r"copied to planted-project\.LICENSE"):
        registry([first, other])


def test_license_path() -> None:
    """A licence copy is named after the project and the upstream file name."""
    provenance = base.Provenance("Halide / LLVM", "r", "c", {}, "MIT", "(c)", ())
    assert base.license_path(pathlib.Path("l"), provenance, "a/b/NOTICE.txt") == pathlib.Path(
        "l/halide-llvm.NOTICE.txt"
    )


def test_tokens() -> None:
    """The tokenizer skips comments and character literals, decodes string tokens and preserves raw string contents."""
    tokens = cpp.tokens('// f(R"(x)")\n/* g( */ f(R"(\n{rt0} \\n\n)", "a\\"b\\n", \'(\');')
    assert [(t.kind, t.text, t.line) for t in tokens] == [
        ("name", "f", 2),
        ("punctuation", "(", 2),
        ("string", "\n{rt0} \\n\n", 2),
        ("punctuation", ",", 4),
        ("string", 'a"b\n', 4),
        ("punctuation", ",", 4),
        ("punctuation", ")", 4),
        ("punctuation", ";", 4),
    ]


def test_tokens_reject_unknown_escapes() -> None:
    """An escape the tokenizer does not decode is a PortError, not a wrong string."""
    with pytest.raises(base.PortError, match=r"line 2: string escape \\x"):
        cpp.tokens('\nf("\\x41");')


def test_tests_and_statements() -> None:
    """A test's name, line and statements; an `if`, `else` or `for` with its block is one statement."""
    source = cpp.tokens(
        "TEST_F(Fixture,\n  Name) {\n  a(1);\n  if (b) { c(); } else { d(); }\n  for (;;) { e(); }\n  f();\n}"
    )
    ((name, line, body),) = cpp.tests(source, "TEST_F")
    assert (name, line) == ("Name", 1)
    assert [" ".join(t.text for t in statement) for statement in cpp.statements(body)] == [
        "a ( 1 )",
        "if ( b ) { c ( ) ; }",
        "else { d ( ) ; }",
        "for ( ; ; ) { e ( ) ; }",
        "f ( )",
    ]


def port_command(monkeypatch: pytest.MonkeyPatch, port: base.Port, *arguments: str) -> int:
    """The exit status of `python -m musym_bench port` with `port` registered."""
    monkeypatch.setitem(command_line.PORTS, port.name, port)
    monkeypatch.setattr(sys, "argv", ["musym_bench", "port", port.name, *arguments])
    try:
        command_line.main()
    except SystemExit as exit_:
        return exit_.code if isinstance(exit_.code, int) else 1
    return 0


def test_port_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`port --update` writes the corpus, the upstream answers and the licence; `port` fails when a copy differs."""
    upstream = planted_checkout(tmp_path / "upstream")
    port = planted_port(upstream)
    corpora = tmp_path / "corpora"
    monkeypatch.setattr(runner, "CORPORA_DIR", corpora)
    out = str(tmp_path / "out")
    assert port_command(monkeypatch, port, str(upstream), out) == 1  # corpora/ is empty
    assert capsys.readouterr().out.count(": no ") == 3
    assert port_command(monkeypatch, port, str(upstream), out, "--update") == 0
    assert (
        lzma.decompress((corpora / "planted-tests.tsv.xz").read_bytes())
        == b"canon\t1\tx + 0\t0 <= x\nrange\t1\tx\t0 <= x\n"
    )
    assert lzma.decompress((corpora / "planted-tests.upstream.xz").read_bytes()) == b"x\n0,inf\n"
    licence = corpora / "licenses" / "planted-project.LICENSE"
    assert base.sha256(licence) == port.provenance.files["LICENSE"]
    capsys.readouterr()
    assert port_command(monkeypatch, port, str(upstream), out) == 0
    assert capsys.readouterr().out.count("matches") == 3
    licence.write_text("changed\n")
    assert port_command(monkeypatch, port, str(upstream), out) == 1
    assert "LICENSE: DIFFERS from" in capsys.readouterr().out
    shutil.copyfile(upstream / "LICENSE", licence)
    (corpora / "planted-tests.upstream.xz").write_bytes(lzma.compress(b"x\n0,9\n"))
    assert port_command(monkeypatch, port, str(upstream), out) == 1
    assert "planted-tests.upstream: DIFFERS from" in capsys.readouterr().out


def test_port_command_conflict(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A query with two upstream answers ends `port` with a message that names both cases."""
    upstream = planted_checkout(tmp_path / "upstream", "canon|x + 0|x\ncanon|x + 0|0\n")
    monkeypatch.setattr(runner, "CORPORA_DIR", tmp_path / "corpora")
    monkeypatch.setitem(command_line.PORTS, "planted-tests", planted_port(upstream))
    monkeypatch.setattr(sys, "argv", ["musym_bench", "port", "planted-tests", str(upstream), str(tmp_path)])
    with pytest.raises(SystemExit, match="tests.txt:1 test.*tests.txt:2 test"):
        command_line.main()


def answers_tool(answers: dict[str, list[str]]) -> Callable[[list[str]], None]:
    """A stand-in for musym-bench: `answer` writes the planted answers of a corpus, `normalize` copies."""

    def run_tool(command: list[str]) -> None:
        if command[1] == "normalize":
            shutil.copy(command[2], command[3])
            return
        corpus = pathlib.Path(command[3]).stem
        kinds = [line.split("\t")[0] for line in pathlib.Path(command[3]).read_text().splitlines()]
        lines = [
            f"{n}\t{kind}\t5\t{text}\n" for n, (kind, text) in enumerate(zip(kinds, answers[corpus], strict=True), 1)
        ]
        pathlib.Path(command[4]).write_text("# planted\n" + "".join(lines))

    return run_tool


QUERIES = "prove\t1\tx <= 3\t0 <= x\x1fx <= 2\nrange\t1\tx\t0 <= x\x1fx <= 2\ncanon\t1\tx - x\t\n"


def test_upstream_answerer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Upstream answers use zero as a placeholder. The table and summary.json omit their timings."""
    corpora = tmp_path / "corpora"
    corpora.mkdir()
    for name in ("c", "d"):
        (corpora / f"{name}.tsv.xz").write_bytes(lzma.compress(QUERIES.encode()))
    (corpora / "c.upstream.xz").write_bytes(lzma.compress(b"True\n0,2\n0\n"))
    monkeypatch.setattr(runner, "CORPORA_DIR", corpora)
    monkeypatch.setattr(
        runner, "run_tool", answers_tool({"c": ["Indeterminate", "0,5", "0"], "d": ["True", "0,2", "x"]})
    )
    out = tmp_path / "out"
    runner.run("tool", out, ["A", "upstream"], ["c", "d"], 1)
    assert (out / "c.upstream.answers").read_text() == (
        "# upstream c.upstream.xz\n1\tprove\t0\tTrue\n2\trange\t0\t0,2\n3\tcanon\t0\t0\n"
    )
    assert not (out / "d.upstream.answers").exists()
    table.print_table(out, ["A", "upstream"], ["c", "d"], set())
    text = capsys.readouterr().out
    assert "| upstream | **0** (1) | - |" in text  # proofs: only upstream decides on c
    assert "| upstream | - | - |" in text  # time: upstream has none
    assert "nanoseconds" not in json.loads((out / "summary.json").read_text())["pairs"]["c/upstream"]


def test_upstream_answers_one_per_query(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`write_upstream` fails when the upstream answers are not one per query, and the error gives both counts."""
    (tmp_path / "c.upstream.xz").write_bytes(lzma.compress(b"True\n0,2\n"))
    (tmp_path / "c.tsv").write_text(QUERIES)
    monkeypatch.setattr(runner, "CORPORA_DIR", tmp_path)
    with pytest.raises(CorpusMismatchError, match="2 upstream answers for 3 queries"):
        runner.write_upstream("c", tmp_path / "c.tsv", tmp_path)


@pytest.mark.parametrize("port", PORTS.values(), ids=PORTS)
def test_one_answer_per_query(port: base.Port) -> None:
    """Check line counts even when only some of the port's files are available."""
    files = [
        runner.CORPORA_DIR / f"{port.name}.tsv.xz",
        runner.CORPORA_DIR / f"{port.name}.upstream.xz",
        *(runner.EXPECTED_DIR / f"{port.name}.{answerer}.xz" for answerer in runner.ANSWERERS),
    ]
    files_to_check = [path for path in files if runner.REQUIRE_CORPUS_DATA or path.exists()]
    if not files_to_check:
        pytest.skip(f"no local corpus or answers for {port.name}")
    lines = {path.name: lzma.decompress(path.read_bytes()).decode().count("\n") for path in files_to_check}
    assert len(set(lines.values())) == 1, lines


@pytest.mark.parametrize("port", PORTS.values(), ids=PORTS)
def test_registration(port: base.Port) -> None:
    """Check CMake registration, documentation and licence copies even without a local corpus."""
    cmake = (runner.BENCH_DIR / "CMakeLists.txt").read_text()
    assert port.name in re.findall(r"list\(APPEND MUSYM_BENCH_CORPORA (\S+)\)", cmake)
    assert f"| `{port.name}` |" in (runner.BENCH_DIR / "CORPORA.md").read_text()
    third_party = (runner.CORPORA_DIR / "THIRD_PARTY.md").read_text()
    assert f"## {port.name}\n" in third_party
    entry = third_party.split(f"## {port.name}\n")[1].split("\n## ")[0]
    labels = re.findall(r"^- ([^:]+):", entry, re.MULTILINE)
    assert labels == [
        "Corpus files",
        "Upstream project",
        "Commit",
        "Upstream files",
        "Upstream copyright notices",
        "Upstream licence",
        "Upstream NOTICE",
        "Translation",
    ]
    # The entry states provenance and the upstream licence; the licence of the derived files is not its to state.
    assert "distributed under" not in entry
    provenance = port.provenance
    for field in (provenance.repository, provenance.commit, provenance.spdx, provenance.copyright):
        assert field in entry
    for name in (f"`corpora/{port.name}.tsv.xz`", f"`corpora/{port.name}.upstream.xz`", f"`{port.cases.__module__}`"):
        assert name in entry
    for path, digest in provenance.files.items():
        if path in provenance.licenses:
            copy = base.license_path(runner.CORPORA_DIR / "licenses", provenance, path)
            assert base.sha256(copy) == digest
            assert f"`licenses/{copy.name}`" in entry
        else:
            assert f"`{path}`" in entry
