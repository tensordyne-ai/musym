# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the XLA port on planted upstream files: its parsers, the cases of each test and the bytes `port` writes.

The planted tests imitate the form of XLA's xla/hlo/analysis/indexing_map_test.cc and symbolic_expr_test.cc; their maps
and expressions are made up for these tests, not copied from XLA.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, xla

PLANTED = r"""
// A comment with a map in it is not a test: (d0) -> (d0), domain: d0 in [0, 1]
TEST_F(IndexingMapTest, Planted_Simplify) {
  auto indexing_map = Parse(R"(
    (d0, d1)[s0]{rt0} -> (d0 floordiv 4 + d1 / 2, -d0 mod 3, max(d1, s0) ceildiv 2, min(s0, rt0)),
    domain:
    d0 in [0, 7],
    d1 in [-3, 3],
    s0 in [2, 2],
    rt0 in [0, 9],
    d0 + d1 in [0, 9]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
    (d0, d1)[s0]{rt0} -> (d0 floorDiv 4 + d1 / 2, -d0 mod 3, max(d1, 2) ceilDiv 2, min(rt0, 2)),
    domain:
    d0 in [0, 6],
    d1 in [-3, 3],
    s0 in [2, 2],
    rt0 in [0, 9],
    d0 mod 2 in [0, 0]
  )"));
}

TEST_F(IndexingMapTest, Planted_Unchanged) {
  auto indexing_map = Parse("(d0) -> ((d0 - 1) * -4), domain: d0 in [1, 5]");
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest, Planted_Skips) {
  auto empty = Parse("(d0) -> (d0), domain: d0 in [3, 2]");
  EXPECT_THAT(empty, MatchIndexingMap("KNOWN EMPTY"));
  auto parsed = Parse("(d0) -> (d0), domain: d0 in [0, 3], 0 in [0, 1]");
  EXPECT_THAT(parsed, MatchIndexingMap("(d0) -> (d0), domain: d0 in [0, 3]"));
  auto twice = Parse("(d0) -> (d0 mod 4), domain: d0 in [0, 3]");
  EXPECT_TRUE(twice.Simplify());
  EXPECT_FALSE(twice.Simplify());
  auto by_symbol = Parse("(d0)[s0] -> (d0 mod s0), domain: d0 in [0, 3], s0 in [1, 4]");
  EXPECT_FALSE(by_symbol.Simplify());
  auto reserved = Parse("(floor) -> (floor + 1), domain: floor in [0, 3]");
  EXPECT_FALSE(reserved.Simplify());
  auto renamed = Parse("(d0) -> (d0), domain: d0 in [0, 3]");
  renamed.Simplify();
  EXPECT_THAT(renamed, MatchIndexingMap("(d1) -> (d1), domain: d1 in [0, 3]"));
  auto negative = Parse("(d0) -> (d0), domain: d0 in [0, 9], d0 / -2 in [-3, -1]");
  EXPECT_TRUE(negative.Simplify());
  EXPECT_THAT(negative, MatchIndexingMap("(d0) -> (d0), domain: d0 in [2, 7]"));
  ExpectHashes({Parse("(d0) -> (d0), domain: d0 in [0, 1]")});
}

TEST_F(IndexingMapTest, Planted_Composition) {
  auto producer = Parse("(d0) -> (d0 * 2), domain: d0 in [0, 7]");
  auto consumer = Parse("(d0) -> (d0 + 1), domain: d0 in [0, 7]");
  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(composed, MatchIndexingMap("(d0) -> ((d0 + 1) * 2), domain: d0 in [0, 7], d0 * 2 in [0, 7]"));
  EXPECT_TRUE(composed.Simplify());
  EXPECT_THAT(composed, MatchIndexingMap("(d0) -> (d0 * 2 + 2), domain: d0 in [0, 3]"));
}

TEST_F(IndexingMapTest, Planted_Ranges) {
  auto indexing_map = Parse("(d0, d1) -> (d0 floordiv 2, d1), domain: d0 in [0, 9], d1 in [-2, 2], d0 + d1 in [0, 4]");
  EXPECT_THAT(indexing_map.ComputeResultRanges(), ElementsAre(Interval{0, 3}, Interval{-2, 2}));
  indexing_map.ClearConstraints();
  EXPECT_THAT(indexing_map.ComputeResultRanges(), ElementsAre(Interval{0, 4}, Interval{-2, 2}));
  RangeEvaluator range_evaluator(indexing_map, &mlir_context_);
  SymbolicExpr d0 = CreateDimExpr(0, &mlir_context_);
  SymbolicExpr d1 = CreateDimExpr(1, &mlir_context_);
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0.max(d1) % 4 - d1), (Interval{-2, 5}));
  EXPECT_TRUE(range_evaluator.IsAlwaysPositiveOrZero(d0));
  EXPECT_FALSE(range_evaluator.IsAlwaysPositiveOrZero(d1));
}

TEST_F(IndexingMapTest, Planted_Bare) {
  auto bare = Parse("(d0, d1) -> (d0, d1), domain: d0 in [5, 5], d1 in [0, 3]");
  EXPECT_TRUE(bare.Simplify());
  EXPECT_THAT(bare, MatchIndexingMap("(d0, d1) -> (5, d1), domain: d0 in [5, 5], d1 in [0, 3]"));
}

TEST_F(IndexingMapTest, Planted_NoMapText) {
  EXPECT_EQ(ToVariableName(VariableKind::kPlanted), "planted");
}
"""
PLANTED_EXPRESSIONS = r"""
struct SymbolicExprTest : public ::testing::Test {
 protected:
  SymbolicExprTest() {
    v0 = CreateSymbolicVariable(0, &ctx);
    v1 = CreateSymbolicVariable(1, &ctx);
    c2 = CreateSymbolicConstant(2, &ctx);
    c7 = CreateSymbolicConstant(-7, &ctx);
  }
  SymbolicExpr v0, v1, c2, c7;
};

TEST_F(SymbolicExprTest, Planted_Canonicalize) {
  SymbolicExpr named = (v0 + c2) * 3 - v1;
  EXPECT_EQ(named.Canonicalize().ToString(), "v0 * 3 - v1 + 6");
  EXPECT_EQ((v0.floorDiv(c2) + v1.ceilDiv(-2)).Canonicalize().ToString(), "v0 / 2 - v1 / 2");
  EXPECT_EQ((v0.min(v1).max(c7)).Canonicalize().ToString(), "max(min(v0, v1), -7)");
  EXPECT_EQ((v0 % c7).Canonicalize().ToString(), "v0 mod -7");
  EXPECT_EQ(((v0 * 4) / 2).Canonicalize().ToString(), "v0 * 2");
}

TEST_P(SymbolicExprParamTest, Planted_Param) {
  auto c = CreateSymbolicConstant(GetParam(), &ctx);
  EXPECT_EQ(c.Evaluate({}), GetParam());
}

TEST_F(SymbolicExprTest, Planted_Local) {
  auto c2 = CreateSymbolicConstant(5, &ctx);
  EXPECT_EQ((v0 + c2).Canonicalize().ToString(), "v0 + 5");
}
"""
SIMPLIFY_FACTS = (
    "0 <= d0",
    "d0 <= 7",
    "-3 <= d1",
    "d1 <= 3",
    "s0 == 2",
    "0 <= rt0",
    "rt0 <= 9",
    "0 <= d0 + d1",
    "d0 + d1 <= 9",
)
SIMPLIFY_AFTER = ("0 <= d0", "d0 <= 6", "-3 <= d1", "d1 <= 3", "s0 == 2", "0 <= rt0", "rt0 <= 9", "mod(d0, 2) == 0")
RANGE_FACTS = ("0 <= d0", "d0 <= 9", "-2 <= d1", "d1 <= 2")
# Each case of the planted file: line, test, queries as (kind, text, answer), skip reason and detail.
EXPECTED = [
    # A result whose expected form prints as the result itself claims nothing.
    (4, "Planted_Simplify", [], "unchanged"),
    (4, "Planted_Simplify", [], "unchanged"),
    (
        4,
        "Planted_Simplify",
        [
            ("prove", "ceildiv(max(d1, s0), 2) == ceildiv(max(d1, 2), 2)", "True"),
            ("canon", "ceildiv(max(d1, s0), 2)", "ceildiv(max(d1, 2), 2)"),
        ],
        "",
    ),
    (
        4,
        "Planted_Simplify",
        [("prove", "min(s0, rt0) == min(rt0, 2)", "True"), ("canon", "min(s0, rt0)", "min(rt0, 2)")],
        "",
    ),
    (4, "Planted_Simplify", [("range", "d0", "0,6")], ""),
    (4, "Planted_Simplify", [("range", "mod(d0, 2)", "0,0")], ""),
    (4, "Planted_Simplify", [("range", "d0 + d1", "0,9")], ""),
    (26, "Planted_Unchanged", [], "unchanged"),
    (31, "Planted_Skips", [], "known empty"),
    (33, "Planted_Skips", [], "as parsed"),
    (42, "Planted_Skips", [], "variables differ"),
    (45, "Planted_Skips", [], "negative divisor"),
    (48, "Planted_Skips", [], "other operation ExpectHashes"),
    # A map whose last statement leaves no expected map is read at the end of its test.
    (35, "Planted_Skips", [], "no expected map"),
    (38, "Planted_Skips", [], "mod divisor"),
    (40, "Planted_Skips", [], "reserved name"),
    (
        55,
        "Planted_Composition",
        [("prove", "(d0 + 1)*2 == d0*2 + 2", "True"), ("canon", "(d0 + 1)*2", "d0*2 + 2")],
        "",
    ),
    (55, "Planted_Composition", [("range", "d0", "0,3")], ""),
    (55, "Planted_Composition", [("range", "d0*2", "0,7")], ""),
    (52, "Planted_Composition", [], "other operation ComposeIndexingMaps"),
    (53, "Planted_Composition", [], "other operation ComposeIndexingMaps"),
    (62, "Planted_Ranges", [("range", "floordiv(d0, 2)", "0,3")], ""),
    (62, "Planted_Ranges", [("range", "d1", "-2,2")], ""),
    (64, "Planted_Ranges", [("range", "floordiv(d0, 2)", "0,4")], ""),
    (64, "Planted_Ranges", [("range", "d1", "-2,2")], ""),
    (68, "Planted_Ranges", [("range", "mod(max(d0, d1), 4) - d1", "-2,5")], ""),
    (69, "Planted_Ranges", [("prove", "0 <= d0", "True")], ""),
    (70, "Planted_Ranges", [], "not always true"),
    # A symbol with another expected form keeps its `canon` query.
    (74, "Planted_Bare", [("prove", "d0 == 5", "True"), ("canon", "d0", "5")], ""),
    (74, "Planted_Bare", [], "unchanged"),
    (79, "Planted_NoMapText", [], "no map text"),
]
EXPECTED_EXPRESSIONS = [
    (
        15,
        "Planted_Canonicalize",
        [("prove", "(v0 + 2)*3 - v1 == v0*3 - v1 + 6", "True"), ("canon", "(v0 + 2)*3 - v1", "v0*3 - v1 + 6")],
        "",
    ),
    (
        16,
        "Planted_Canonicalize",
        [
            ("prove", "floordiv(v0, 2) + ceildiv(v1, -2) == floordiv(v0, 2) - floordiv(v1, 2)", "True"),
            ("canon", "floordiv(v0, 2) + ceildiv(v1, -2)", "floordiv(v0, 2) - floordiv(v1, 2)"),
        ],
        "",
    ),
    (17, "Planted_Canonicalize", [], "unchanged"),
    (18, "Planted_Canonicalize", [], "mod divisor"),
    (
        19,
        "Planted_Canonicalize",
        [("prove", "floordiv(v0*4, 2) == v0*2", "True"), ("canon", "floordiv(v0*4, 2)", "v0*2")],
        "",
    ),
    (22, "Planted_Param", [], "no Canonicalize check"),
    # The test binds c2 to 5 in place of the fixture's 2.
    (29, "Planted_Local", [], "unchanged"),
]


def checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted XLA checkout in `directory`: both test files and a licence."""
    for path, source in ((xla.TEST_FILE, PLANTED), (xla.EXPR_FILE, PLANTED_EXPRESSIONS), ("LICENSE", "planted\n")):
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(source)
    return directory


def planted_port(directory: pathlib.Path) -> base.Port:
    """The XLA port with the digests of the planted files pinned in place of the upstream ones."""
    files = {path: base.sha256(directory / path) for path in xla.PROVENANCE.files}
    return dataclasses.replace(xla.PORT, provenance=dataclasses.replace(xla.PROVENANCE, files=files))


def summary(cases: list[base.Case]) -> list[tuple[int, str, list[tuple[str, str, str]], str]]:
    """Each case as (line, test, queries as (kind, text, answer), skip reason and detail)."""
    return [
        (
            case.line,
            case.test,
            [(q.kind, q.text, q.answer) for q in case.queries],
            f"{case.skipped} {case.detail}".strip(),
        )
        for case in cases
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("-d0 mod 2", "mod(-d0, 2)"),
        ("d0 * -4 + s0", "d0*(-4) + s0"),
        ("d0 - d1 - d2", "d0 - d1 - d2"),
        ("d0 - (d1 - d2)", "d0 - (d1 - d2)"),
        ("d0 - (d1 * 2)", "d0 - d1*2"),
        ("-(d0 + d1) * 3", "(-(d0 + d1))*3"),
        ("d0 / 2 / -7", "floordiv(floordiv(d0, 2), -7)"),
        ("d0 floordiv 2 ceildiv 3 mod 5", "mod(ceildiv(floordiv(d0, 2), 3), 5)"),
        ("max(d0, min(d1, 4)) + -3", "max(d0, min(d1, 4)) + (-3)"),
        ("d0 + d1 mod 4 * 2", "d0 + mod(d1, 4)*2"),
    ],
)
def test_expression(source: str, expected: str) -> None:
    """XLA's precedence: a unary minus binds tightest, then `*`, `/` and `mod` from the left, then `+` and `-`."""
    parser = xla.MapParser(source)
    assert base.text(parser.expression()) == expected
    assert not parser.peek()


@pytest.mark.parametrize(
    ("source", "names", "expected"),
    [
        ("d.min(e) % 4 - e.ceilDiv(-2)", {"d": "d0", "e": "s0"}, "mod(min(d0, s0), 4) - ceildiv(s0, -2)"),
        ("(c + d) * -3", {"c": 7, "d": "d0"}, "(7 + d0)*(-3)"),
        ("c / 2", {"c": 7}, "floordiv(7, 2)"),
    ],
)
def test_cpp_expression(source: str, names: dict[str, base.Expr], expected: str) -> None:
    """An expression of XLA's C++ API: names bound to variables and constants, `%` and the SymbolicExpr methods."""
    assert base.text(xla.parse_expression(source, names)) == expected


@pytest.mark.parametrize(
    ("source", "names", "error"),
    [
        ("d0 @ 1", None, "unreadable map text"),
        ("d0 + )", None, "unexpected"),
        ("d0 % 2", None, "trailing '%'"),
        ("d.round(2)", {"d": "d0"}, "no SymbolicExpr method"),
        ("e + 1", {"d": "d0"}, "no SymbolicExpr variable"),
        ("8 * 3 / 2", {}, "C\\+\\+ integer division"),
        ("(-7) % 2", {}, "C\\+\\+ integer division"),
    ],
)
def test_expression_errors(source: str, names: dict[str, base.Expr] | None, error: str) -> None:
    """Invalid XLA syntax and unsupported C++ expressions both raise PortError."""
    with pytest.raises(base.PortError, match=error):
        xla.parse_expression(source, names)


def test_map() -> None:
    """A map's dimensions, range and runtime variables, results, intervals and constraints."""
    parsed = xla.parse_map(
        "(d0)[s0]{rt0} -> (d0 + s0, rt0), domain: d0 in [-4, 0], s0 in [1, 1], rt0 in [0, 2], d0 + s0 in [-3, 1]"
    )
    assert parsed.dims == ("d0",)
    assert parsed.symbols == ("s0", "rt0")
    assert [base.text(result) for result in parsed.results] == ["d0 + s0", "rt0"]
    assert xla.facts(parsed) == (
        "-4 <= d0",
        "d0 <= 0",
        "s0 == 1",
        "0 <= rt0",
        "rt0 <= 2",
        "-3 <= d0 + s0",
        "d0 + s0 <= 1",
    )
    assert xla.parse_map("KNOWN EMPTY").empty


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("(d0) (d0), domain: d0 in [0, 1]", "expected '->'"),
        ("(d0) -> (d0), domain: d1 in [0, 1]", "expected 'd0'"),
        ("(d0) -> (d0), domain: d0 in [0, x]", "expected an integer"),
        ("(d0) -> (d0), domain: d0 in [0, 1] ]", "unexpected"),
        ("(d0) -> (d0) d0", "trailing"),
    ],
)
def test_map_errors(source: str, error: str) -> None:
    """Text that is not an indexing map raises a PortError, which `port` reports instead of skipping the case."""
    with pytest.raises(base.PortError, match=error):
        xla.parse_map(source)


def test_cases(tmp_path: pathlib.Path) -> None:
    """Each check, range claim and skipped case of the planted indexing-map tests, in statement order."""
    cases = [case for case in xla.cases(checkout(tmp_path)) if case.file == xla.TEST_FILE]
    assert summary(cases) == EXPECTED
    facts = {case.queries[0].facts for case in cases if case.test == "Planted_Simplify" and case.queries}
    assert facts == {SIMPLIFY_FACTS, SIMPLIFY_AFTER}
    assert cases[6].queries[0].facts == SIMPLIFY_AFTER  # the dropped constraint, under the facts after
    ranges = [case.queries[0].facts for case in cases if case.test == "Planted_Ranges" and case.queries]
    assert ranges[:2] == [(*RANGE_FACTS, "0 <= d0 + d1", "d0 + d1 <= 4")] * 2
    assert ranges[2:] == [RANGE_FACTS] * 4


def test_canonicalize_cases(tmp_path: pathlib.Path) -> None:
    """Each `Canonicalize` check of the planted symbolic-expression tests is a case without facts."""
    cases = [case for case in xla.cases(checkout(tmp_path)) if case.file == xla.EXPR_FILE]
    assert summary(cases) == EXPECTED_EXPRESSIONS
    assert all(query.facts == () for case in cases for query in case.queries)


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, xla
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in xla.PROVENANCE.files}
port = dataclasses.replace(xla.PORT, provenance=dataclasses.replace(xla.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes, one upstream answer per distinct query."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(xla.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("xla-tests.tsv", "xla-tests.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "xla-tests.tsv").read_text().splitlines()
    answers = (tmp_path / "0" / "xla-tests.upstream").read_text().splitlines()
    expected = [*EXPECTED, *EXPECTED_EXPRESSIONS]
    assert len(corpus) == len(answers) == sum(len(queries) for _line, _test, queries, _skip in expected)
    first = "ceildiv(max(d1, s0), 2) == ceildiv(max(d1, 2), 2)"
    assert corpus[0] == f"prove\t1\t{first}\t" + "\x1f".join(SIMPLIFY_FACTS)
    assert answers[0] == "True"


def test_port_rejects_another_revision(tmp_path: pathlib.Path) -> None:
    """A checkout whose test file is not the pinned one fails before anything is written."""
    upstream = checkout(tmp_path / "upstream")
    port = planted_port(upstream)
    (upstream / xla.TEST_FILE).write_text(PLANTED + "\n")
    with pytest.raises(base.PortError, match="is not the pinned"):
        base.write_port(port, upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()
