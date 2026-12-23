# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates XLA's indexing-map and symbolic-expression tests into the corpus `xla-tests`.

See bench/CORPORA.md, xla-tests.

The translator reads `xla/hlo/analysis/indexing_map_test.cc` and `xla/hlo/analysis/symbolic_expr_test.cc` as text. A
case is one claim of a test. In indexing_map_test.cc:
- A simplification check: a map with a known text, then only `Simplify` calls, then the expected map
  (`MatchIndexingMap` or `MatchIndexingString`). A map's text is known from `Parse` or from an earlier expected map.
  When every `Simplify` call is `EXPECT_FALSE` and no expected map follows, the expected map is the map itself.
  - Each result is a case under the facts of the map before: `prove before == after` with `True` and `canon before`
    with the result after as the upstream answer (`base.simplification`).
  - Each domain entry that the map after adds is a case: `range` of its expression under the facts before, with the
    entry's interval as the upstream answer.
  - Each constraint that the map after drops is a case: `range` of its expression under the facts after.
- `EXPECT_THAT(map.ComputeResultRanges(), ElementsAre(Interval{a, b}, ...))`: one `range` case per result.
- `EXPECT_EQ(evaluator.ComputeExpressionRange(e), (Interval{a, b}))`: a `range` case.
  `EXPECT_TRUE(evaluator.IsAlwaysPositiveOrZero(e))`: `prove 0 <= e` with `True`.
A map from `Parse` that enters none of these checks is one skipped case, and so is a test without such a map.

In symbolic_expr_test.cc, `EXPECT_EQ(e.Canonicalize().ToString(), "form")` is a simplification case without facts:
`e` is a C++ expression over the fixture's `CreateSymbolicVariable` and `CreateSymbolicConstant` members, and `form`
the expected form. A test without such a check is one skipped case.

The facts of a map are its domain. `v in [a, b]` for a dimension, range or runtime variable and `e in [a, b]` for a
constraint become `a <= e` and `e <= b`, or `e == a` when `a == b`.

Semantics, from XLA's `SymbolicExpr::Evaluate` and `SafeEvaluateSymbolicExpr` (symbolic_expr.cc), its operators
(symbolic_expr.h: `/` is `floorDiv`, `%` is `kMod`) and its parsers (`ParseIndexingMap` in
indexing_map_serialization.cc, `SymbolicExprParserImpl` in symbolic_map_serialization.cc):
- `a / b`, `a floordiv b` and `a floorDiv b` are `llvm::divideFloorSigned`: `floordiv(a, b)`.
- `a ceildiv b` and `a ceilDiv b` are `llvm::divideCeilSigned`: `ceildiv(a, b)`.
- `a mod b`: `Evaluate` returns `(a % b + |b|) % b` with C++'s truncating `%`. That is the remainder of floor division
  for `b > 0` and a nonnegative value for `b < 0`, where musym's `mod(a, b)` takes the sign of `b`.
  `SafeEvaluateSymbolicExpr` leaves `b <= 0` undefined. So `a mod b` becomes `mod(a, b)` for a literal `b > 0` only.
- `min(a, b)`, `max(a, b)`, `+`, `-` and `*` are the same. A unary minus binds tighter than `*`, `/` and `mod`:
  `-d0 mod 2` is `mod(-d0, 2)`. XLA computes in int64; the corpus syntax has unbounded integers.

Skipped cases, by reason:
- `other operation`: the map goes through an operation other than `Simplify`, such as `ComposeIndexingMaps`,
  `RemoveUnusedVars` or `RescaleSymbols` (the detail names it), or a test's helper reads it.
- `known empty`: the map before or after is `KNOWN EMPTY`; no expression is claimed.
- `as parsed`: an expected map follows a known map without a `Simplify` call between; it checks the parser.
- `no expected map`: `Simplify` changes the map, and the test only checks that a second call changes nothing.
- `no map text`: the test builds its maps with the C++ API, or builds none.
- `no Canonicalize check`: a test of symbolic_expr_test.cc without `Canonicalize`.
- `not always true`: `EXPECT_FALSE(IsAlwaysPositiveOrZero(e))` says that `0 <= e` is not always true, which no query
  states.
- `unchanged`: the expected form prints as the expression itself; it claims no simplification.
- `mod divisor`: `mod` by a divisor that is not a positive literal.
- `reserved name`: a variable named like a function of the corpus syntax.
- `variables differ`: the expected map has other variables or another number of results.
- `negative divisor`: a constraint of the map before divides by a negative literal. `SimplifyConstraintRangeOnce`
  (indexing_map.cc) solves `x / c in [a, b]` for `c < 0` as `x / |c| in [-b, -a]`, which is not the floor division
  that `Evaluate` computes: `s0 / -3 in [-11, -5]` holds for `s0` in [13, 33], and the test expects [15, 35].
"""

import dataclasses
import pathlib
import re
from collections.abc import Callable, Sequence

from musym_bench.ports import cpp
from musym_bench.ports.base import (
    RESERVED,
    UNCHANGED,
    Case,
    Expr,
    Op,
    Port,
    PortError,
    Provenance,
    Query,
    interval_facts,
    simplification,
    text,
)

TEST_FILE = "xla/hlo/analysis/indexing_map_test.cc"
EXPR_FILE = "xla/hlo/analysis/symbolic_expr_test.cc"
PROVENANCE = Provenance(
    project="XLA",
    repository="https://github.com/openxla/xla",
    commit="c7ab5cfd5fbc6b8aa40810aa7d69044e8b61a1ad",
    files={
        TEST_FILE: "df487975f25982d59f3d97541992be9f988d6b4e2f05808a2e748b4c9d333872",
        EXPR_FILE: "5e35492433321f73b8fab83fc88c9d42cf63bee8873423d3d58e90e156c97ce5",
        "LICENSE": "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
    },
    spdx="Apache-2.0",
    copyright="Copyright 2023 The OpenXLA Authors. Copyright 2025 The OpenXLA Authors.",
    licenses=("LICENSE",),
)

OTHER_OPERATION = "other operation"
KNOWN_EMPTY = "known empty"
AS_PARSED = "as parsed"
NO_EXPECTED_MAP = "no expected map"
NO_MAP_TEXT = "no map text"
NOT_ALWAYS_TRUE = "not always true"
MOD_DIVISOR = "mod divisor"
RESERVED_NAME = "reserved name"
VARIABLES_DIFFER = "variables differ"
NEGATIVE_DIVISOR = "negative divisor"
NO_CANONICALIZE = "no Canonicalize check"
# The end of `EXPECT_EQ(e.Canonicalize().ToString(), "...")`'s first argument.
CANONICALIZED = [".", "Canonicalize", "(", ")", ".", "ToString", "(", ")"]
CREATE = {"CreateSymbolicVariable", "CreateSymbolicConstant"}

MAP_TOKEN = re.compile(r"\s*(->|[A-Za-z_]\w*|\d+|[-+*/%()\[\]{},:.])")
# The infix operators of XLA's expression syntax at the precedence of `*`, and of the C++ API's `%`.
DIVISIONS = {
    "/": "floordiv",
    "floordiv": "floordiv",
    "floorDiv": "floordiv",
    "ceildiv": "ceildiv",
    "ceilDiv": "ceildiv",
    "mod": "mod",
    "%": "mod",
}
# The C++ API's methods that build a binary expression: `a.min(b)`.
METHODS = {"min": "min", "max": "max", "floorDiv": "floordiv", "ceilDiv": "ceildiv"}
EXPECTATIONS = {"EXPECT_TRUE": True, "EXPECT_FALSE": False}


class SkipError(Exception):
    """A case that the corpus cannot state; its message is the reason."""


@dataclasses.dataclass(frozen=True)
class Map:
    """An indexing map: its variables, results and domain, or `KNOWN EMPTY`."""

    dims: tuple[str, ...]
    symbols: tuple[str, ...]  # range variables, then runtime variables
    results: tuple[Expr, ...]
    intervals: tuple[tuple[str, int, int], ...]  # each variable's interval, in declaration order
    constraints: tuple[tuple[Expr, int, int], ...]
    empty: bool = False


class CppInteger(int):
    """An integer literal of a C++ expression: C++ computes on two of them with its own integer arithmetic."""


def is_cpp_integer(expr: Expr) -> bool:
    """Whether C++ computes `expr` as a C++ integer: a C++ literal, or an operation on C++ integers only."""
    if isinstance(expr, Op):
        return all(is_cpp_integer(arg) for arg in expr.args)
    return isinstance(expr, CppInteger)


class MapParser:
    """Parses XLA's printed indexing maps and symbolic expressions, and expressions of its C++ API.

    The grammar is `ParseIndexingMap`'s and `SymbolicExprParserImpl`'s. With `names`, the expression is one of the C++
    API: each name is a C++ variable bound to a map variable or a constant, `%` and the methods `min`, `max`,
    `floorDiv` and `ceilDiv` are read, and a `/` or `%` of two C++ integers, which C++ truncates, is a PortError.
    """

    def __init__(self, source: str, names: dict[str, Expr] | None = None) -> None:
        self.tokens: list[str] = []
        position = 0
        while position < len(source.rstrip()):
            match = MAP_TOKEN.match(source, position)
            if not match:
                raise PortError(f"unreadable map text at {source[position : position + 20]!r}")
            self.tokens.append(match[1])
            position = match.end()
        self.position = 0
        self.names = names

    def peek(self) -> str:
        """The next token, or an empty string at the end."""
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def next(self) -> str:
        """Consumes the next token."""
        word = self.peek()
        self.position += 1
        return word

    def expect(self, word: str) -> None:
        """Consumes `word`, or fails."""
        if self.next() != word:
            raise PortError(f"expected {word!r} in {' '.join(self.tokens)!r}")

    def names_in(self, close: str) -> list[str]:
        """A comma-separated list of names up to `close`, after its opening bracket."""
        names = []
        while self.peek() != close:
            names.append(self.next())
            if self.peek() == ",":
                self.next()
        self.next()
        return names

    def integer(self) -> int:
        """An integer literal with an optional minus."""
        sign = -1 if self.peek() == "-" and self.next() else 1
        word = self.next()
        if not word.isdigit():
            raise PortError(f"expected an integer, not {word!r}")
        return sign * int(word)

    def interval(self) -> tuple[int, int]:
        """`in [a, b]`."""
        self.expect("in")
        self.expect("[")
        low = self.integer()
        self.expect(",")
        high = self.integer()
        self.expect("]")
        return low, high

    def map(self) -> Map:
        """A whole map: `(d0)[s0]{rt0} -> (results), domain: ...`, or `KNOWN EMPTY`."""
        if self.tokens == ["KNOWN", "EMPTY"]:
            self.position = 2
            return Map((), (), (), (), (), empty=True)
        self.expect("(")
        dims = self.names_in(")")
        symbols = []
        for opening, close in (("[", "]"), ("{", "}")):
            if self.peek() == opening:
                self.next()
                symbols += self.names_in(close)
        self.expect("->")
        self.expect("(")
        results = []
        while self.peek() != ")":
            results.append(self.expression())
            if self.peek() == ",":
                self.next()
        self.next()
        intervals, constraints = self.domain([*dims, *symbols]) if self.peek() == "," else ([], [])
        empty = any(low > high for _expr, low, high in [*intervals, *constraints])
        return Map(tuple(dims), tuple(symbols), tuple(results), tuple(intervals), tuple(constraints), empty)

    def domain(self, variables: list[str]) -> tuple[list[tuple[str, int, int]], list[tuple[Expr, int, int]]]:
        """`, domain: v in [a, b], ..., e in [a, b], ...`: the interval of each variable in order, then constraints."""
        self.expect(",")
        self.expect("domain")
        self.expect(":")
        intervals: list[tuple[str, int, int]] = []
        for name in variables:
            self.expect(name)
            intervals.append((name, *self.interval()))
            if self.peek() == ",":
                self.next()
        constraints: list[tuple[Expr, int, int]] = []
        while self.peek():
            constraints.append((self.expression(), *self.interval()))
            if self.peek() == ",":
                self.next()
        return intervals, constraints

    def expression(self) -> Expr:
        """A sum: `term (('+' | '-') term)*`."""
        result = self.term()
        while self.peek() in ("+", "-"):
            operator = self.next()
            result = Op(operator, (result, self.term()))
        return result

    def term(self) -> Expr:
        """A product or division: `factor (('*' | '/' | 'floordiv' | 'ceildiv' | 'mod') factor)*`."""
        result = self.factor()
        while self.peek() == "*" or (self.peek() in DIVISIONS and (self.peek() != "%" or self.names is not None)):
            operator = self.next()
            right = self.factor()
            if operator in ("/", "%") and is_cpp_integer(result) and is_cpp_integer(right):
                raise PortError(f"C++ integer division in {' '.join(self.tokens)!r}")
            result = Op("*" if operator == "*" else DIVISIONS[operator], (result, right))
        return result

    def factor(self) -> Expr:
        """A negation, `min(a, b)`, `max(a, b)`, a parenthesized sum, a variable or a literal."""
        word = self.next()
        if word == "-":
            operand = self.factor()
            if isinstance(operand, CppInteger):
                return CppInteger(-operand)
            return -operand if isinstance(operand, int) else Op("neg", (operand,))
        if word in ("min", "max") and self.peek() == "(":
            self.next()
            first = self.expression()
            self.expect(",")
            second = self.expression()
            self.expect(")")
            result: Expr = Op(word, (first, second))
        elif word == "(":
            result = self.expression()
            self.expect(")")
        elif word.isdigit():
            result = int(word) if self.names is None else CppInteger(word)
        elif re.fullmatch(r"[A-Za-z_]\w*", word) and word not in DIVISIONS:
            result = word if self.names is None else self.bound(word)
        else:
            raise PortError(f"unexpected {word!r} in {' '.join(self.tokens)!r}")
        while self.names is not None and self.peek() == "." and self.position + 1 < len(self.tokens):
            self.next()
            method = self.next()
            if method not in METHODS:
                raise PortError(f"no SymbolicExpr method {method!r}")
            self.expect("(")
            argument = self.expression()
            self.expect(")")
            result = Op(METHODS[method], (result, argument))
        return result

    def bound(self, name: str) -> Expr:
        """The map variable or constant that the C++ name `name` holds."""
        assert self.names is not None  # noqa: S101  # only called with names
        if name not in self.names:
            raise PortError(f"no SymbolicExpr variable {name!r}")
        return self.names[name]


def parse_expression(source: str, names: dict[str, Expr] | None = None) -> Expr:
    """The expression `source`, of XLA's syntax or, with `names`, of its C++ API; a PortError if it is not one."""
    parser = MapParser(source, names)
    result = parser.expression()
    if parser.peek():
        raise PortError(f"trailing {parser.peek()!r} in {source!r}")
    return result


def parse_map(source: str) -> Map:
    """The map that `source` prints; a PortError if it is not one."""
    parser = MapParser(source)
    result = parser.map()
    if parser.peek():
        raise PortError(f"trailing {parser.peek()!r} in {source!r}")
    return result


def checked(expr: Expr) -> Expr:
    """`expr`, if the corpus syntax states it with XLA's semantics; a SkipError with the reason otherwise."""
    if isinstance(expr, str) and expr in RESERVED:
        raise SkipError(RESERVED_NAME)
    if isinstance(expr, Op):
        if expr.name == "mod" and not (isinstance(expr.args[1], int) and expr.args[1] > 0):
            raise SkipError(MOD_DIVISOR)
        for arg in expr.args:
            checked(arg)
    return expr


def divides_by_negative(expr: Expr) -> bool:
    """Whether `expr` holds a floor division by a negative literal."""
    if not isinstance(expr, Op):
        return False
    negative = expr.name == "floordiv" and isinstance(expr.args[1], int) and expr.args[1] < 0
    return negative or any(divides_by_negative(arg) for arg in expr.args)


def facts(source: Map) -> tuple[str, ...]:
    """The domain of a map as relations; a SkipError if one cannot be stated."""
    entries: list[tuple[Expr, int, int]] = [*source.intervals, *source.constraints]
    return tuple(fact for expr, low, high in entries for fact in interval_facts(text(checked(expr)), low, high))


def entry_texts(entries: Sequence[tuple[Expr, int, int]]) -> list[tuple[str, int, int]]:
    """Each domain entry as (text, low, high)."""
    return [(text(expr), low, high) for expr, low, high in entries]


def result_queries(before: Expr, after: Expr, given: tuple[str, ...]) -> list[Query]:
    """The queries of the simplification of `before` to `after` under `given`; a SkipError when they print alike."""
    queries = simplification(text(checked(before)), text(checked(after)), given)
    if not queries:
        raise SkipError(UNCHANGED)
    return list(queries)


def range_query(expr: Expr, given: tuple[str, ...], low: int, high: int) -> list[Query]:
    """`range expr` with XLA's interval."""
    return [Query("range", text(checked(expr)), given, f"{low},{high}")]


@dataclasses.dataclass
class Tracked:
    """A C++ variable that holds an indexing map, its known text and what the test did to it since."""

    map: Map | None
    line: int
    parsed: bool
    ops: list[tuple[str, bool | None]] = dataclasses.field(default_factory=list)
    used: bool = False


INTERVAL = re.compile(r"Interval \{ (-? ?\d+) , (-? ?\d+) \}")


def integer(source: str) -> int:
    """An integer that the C++ tokens print as `- 5` or `5`."""
    return int(source.replace(" ", ""))


def operation(statement: list[cpp.Token], words: list[str], index: int) -> str:
    """What a statement does to the map named at `index`: a method, an operator or the function it is passed to."""
    if words[index + 1 : index + 2] == ["."] and index + 2 < len(words):
        return words[index + 2]
    for neighbour in (index + 1, index - 1):
        if 0 <= neighbour < len(words) and words[neighbour] in ("*", "+", "-", "/", "%"):
            return "operator" + words[neighbour]
    return cpp.enclosing_call(statement, index) or words[0]


class TestReader:
    """Reads the statements of one test and collects its cases in statement order."""

    def __init__(self, test: str, line: int) -> None:
        self.test = test
        self.line = line
        self.cases: list[Case] = []
        self.maps: dict[str, Tracked] = {}
        self.evaluators: dict[str, str] = {}  # each RangeEvaluator variable and the map variable it reads
        self.exprs: dict[str, tuple[str, int]] = {}  # each SymbolicExpr variable: dimension or symbol, and index

    def stated(self, line: int, build: Callable[[], list[Query]]) -> None:
        """Adds the case whose queries `build()` returns, or a skipped case when it raises a SkipError."""
        try:
            self.cases.append(Case(TEST_FILE, line, self.test, tuple(build())))
        except SkipError as error:
            self.skip(line, str(error))

    def skip(self, line: int, reason: str, detail: str = "") -> None:
        """Adds a skipped case."""
        self.cases.append(Case(TEST_FILE, line, self.test, skipped=reason, detail=detail))

    def read(self, statements: list[list[cpp.Token]]) -> list[Case]:
        """The cases of the test's statements; one `no map text` case when there is none."""
        handlers = (
            self.parse,
            self.expectation,
            self.result_ranges,
            self.simplify,
            self.clear_constraints,
            self.evaluator,
            self.symbolic_expr,
            self.expression_claim,
            self.read_only,
        )
        for statement in statements:
            words = [token.text for token in statement]
            if not any(handle(statement, words) for handle in handlers):
                self.other(statement, words)
        for name in list(self.maps):
            self.finish(name)
        if not self.cases:
            self.skip(self.line, NO_MAP_TEXT)
        return self.cases

    def parse(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`map = Parse(R"(...)")`, or a `Parse` call whose map goes straight to another function."""
        found = False
        for index, word in enumerate(words):
            if word != "Parse" or words[index + 1 : index + 2] != ["("]:
                continue
            found = True
            if words[index + 3 : index + 4] != [")"] or statement[index + 2].kind != "string":
                raise PortError(f"line {statement[index].line}: Parse of something other than one string literal")
            source = statement[index + 2]
            if index >= 2 and words[index - 1] == "=" and statement[index - 2].kind == "name":
                self.finish(words[index - 2])
                self.maps[words[index - 2]] = Tracked(parse_map(source.text), source.line, parsed=True)
            else:
                self.skip(source.line, OTHER_OPERATION, cpp.enclosing_call(statement, index))
        return found

    def expectation(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`EXPECT_THAT(map, MatchIndexingMap(...))` or `EXPECT_THAT(ToString(map), MatchIndexingString(...))`."""
        if words[:2] != ["EXPECT_THAT", "("]:
            return False
        arguments = cpp.arguments(statement, 1)
        if len(arguments) != 2:
            return False
        subject, matcher = ([token.text for token in argument] for argument in arguments)
        if len(matcher) != 4 or matcher[0] not in ("MatchIndexingMap", "MatchIndexingString"):
            return False
        if len(subject) == 4 and subject[:2] == ["ToString", "("]:
            subject = subject[2:3]
        if len(subject) != 1:
            return False
        expected = arguments[1][2]
        self.expected(subject[0], parse_map(expected.text), expected.line)
        return True

    def expected(self, name: str, after: Map, line: int) -> None:
        """Adds the cases of the check that ends with the expected map `after`, which `name` then holds."""
        tracked = self.maps.get(name)
        if tracked is None or tracked.map is None:
            self.maps[name] = Tracked(after, line, parsed=False)
            return
        before, others = tracked.map, [op for op, _expected in tracked.ops if op != "Simplify"]
        if before.empty or after.empty:
            self.skip(tracked.line, KNOWN_EMPTY)
        elif others:
            self.skip(tracked.line, OTHER_OPERATION, others[0])
        elif not tracked.ops:
            self.skip(tracked.line, AS_PARSED)
        else:
            self.simplified(before, after, tracked.line)
        tracked.map, tracked.line, tracked.ops, tracked.used = after, line, [], True

    def simplified(self, before: Map, after: Map, line: int) -> None:
        """Adds the cases of a simplification check from the map `before` to the map `after`."""
        if (before.dims, before.symbols, len(before.results)) != (after.dims, after.symbols, len(after.results)):
            self.skip(line, VARIABLES_DIFFER)
            return
        if any(divides_by_negative(expr) for expr, _low, _high in before.constraints):
            self.skip(line, NEGATIVE_DIVISOR)
            return
        try:
            given = facts(before)
        except SkipError as error:
            self.skip(line, str(error))
            return
        for old, new in zip(before.results, after.results, strict=True):
            self.stated(line, lambda old=old, new=new: result_queries(old, new, given))
        old_entries: list[tuple[Expr, int, int]] = [*before.intervals, *before.constraints]
        new_entries: list[tuple[Expr, int, int]] = [*after.intervals, *after.constraints]
        old_keys, new_keys = entry_texts(old_entries), entry_texts(new_entries)
        for (expr, low, high), key in zip(new_entries, new_keys, strict=True):
            if key not in old_keys:
                self.stated(line, lambda expr=expr, low=low, high=high: range_query(expr, given, low, high))
        for (expr, low, high), key in zip(before.constraints, entry_texts(before.constraints), strict=True):
            if key not in new_keys:
                self.stated(line, lambda expr=expr, low=low, high=high: range_query(expr, facts(after), low, high))

    def result_ranges(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`EXPECT_THAT(map.ComputeResultRanges(), ElementsAre(Interval{a, b}, ...))`."""
        if words[:2] != ["EXPECT_THAT", "("] or words[3:6] != [".", "ComputeResultRanges", "("]:
            return False
        tracked = self.maps.get(words[2])
        if tracked is None:
            return False
        intervals = INTERVAL.findall(" ".join(words[6:]))
        if tracked.map is None or tracked.ops:
            self.skip(statement[0].line, OTHER_OPERATION, tracked.ops[0][0] if tracked.ops else "unknown map")
            return True
        if len(intervals) != len(tracked.map.results):
            raise PortError(f"line {statement[0].line}: {len(intervals)} ranges of {len(tracked.map.results)} results")
        given = tracked.map
        for result, (low, high) in zip(given.results, intervals, strict=True):
            self.stated(
                statement[0].line,
                lambda result=result, low=low, high=high: range_query(
                    result, facts(given), integer(low), integer(high)
                ),
            )
        tracked.used = True
        return True

    def simplify(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`map.Simplify(...)`, bare or in `EXPECT_TRUE` or `EXPECT_FALSE`."""
        for index in range(len(words) - 3):
            if statement[index].kind == "name" and words[index + 1 : index + 4] == [".", "Simplify", "("]:
                expected = EXPECTATIONS.get(words[0]) if index == 2 and words[1] == "(" else None
                if words[index] in self.maps:
                    self.maps[words[index]].ops.append(("Simplify", expected))
                return True
        return False

    def clear_constraints(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`map.ClearConstraints()`: the map keeps its variables and results and loses its constraints."""
        if words[1:] != [".", "ClearConstraints", "(", ")"] or words[0] not in self.maps:
            return False
        tracked = self.maps[words[0]]
        if tracked.map is None or tracked.ops:
            tracked.ops.append(("ClearConstraints", None))
        else:
            tracked.map = dataclasses.replace(tracked.map, constraints=())
            tracked.line = statement[0].line
        return True

    def evaluator(self, _statement: list[cpp.Token], words: list[str]) -> bool:
        """`RangeEvaluator evaluator(map, ...)`."""
        if words[:1] != ["RangeEvaluator"] or words[2:3] != ["("] or words[3] not in self.maps:
            return False
        self.evaluators[words[1]] = words[3]
        return True

    def symbolic_expr(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`SymbolicExpr e = CreateDimExpr(i, ...)` or `CreateSymbolExpr(i, ...)`."""
        kinds = {"CreateDimExpr": "dim", "CreateSymbolExpr": "symbol"}
        if words[:1] not in (["SymbolicExpr"], ["auto"]) or words[2:3] != ["="] or words[3] not in kinds:
            return False
        if words[4] != "(" or statement[5].kind != "number":
            raise PortError(f"line {statement[0].line}: {words[3]} of something other than a literal index")
        self.exprs[words[1]] = (kinds[words[3]], int(words[5]))
        return True

    def expression_claim(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """`EXPECT_EQ(r.ComputeExpressionRange(e), (Interval{a, b}))` or `EXPECT_TRUE(r.IsAlwaysPositiveOrZero(e))`.

        `EXPECT_FALSE(evaluator.IsAlwaysPositiveOrZero(e))` is a skipped case.
        """
        methods = ("ComputeExpressionRange", "IsAlwaysPositiveOrZero")
        if words[1:2] != ["("] or words[2] not in self.evaluators or words[3:4] != ["."] or words[4] not in methods:
            return False
        line, tracked = statement[0].line, self.maps.get(self.evaluators[words[2]])
        if tracked is None:
            return False
        given = tracked.map
        tracked.used = True
        end = cpp.closing(statement, 5)
        argument = " ".join(words[6:end])
        if given is None or tracked.ops:
            self.skip(line, OTHER_OPERATION, tracked.ops[0][0] if tracked.ops else "unknown map")
        elif words[0] == "EXPECT_EQ" and words[4] == "ComputeExpressionRange":
            ((low, high),) = INTERVAL.findall(" ".join(words[end:]))
            self.stated(
                line, lambda: range_query(self.expression(argument, given), facts(given), integer(low), integer(high))
            )
        elif words[0] == "EXPECT_TRUE" and words[4] == "IsAlwaysPositiveOrZero":
            self.stated(
                line,
                lambda: [
                    Query("prove", f"0 <= {text(checked(self.expression(argument, given)))}", facts(given), "True")
                ],
            )
        elif words[0] == "EXPECT_FALSE" and words[4] == "IsAlwaysPositiveOrZero":
            self.skip(line, NOT_ALWAYS_TRUE)
        else:
            raise PortError(f"line {line}: unexpected {words[0]} of {words[4]}")
        return True

    def expression(self, source: str, given: Map) -> Expr:
        """The C++ expression `source` over the SymbolicExpr variables of the test, in the variables of `given`."""
        variables = {"dim": given.dims, "symbol": given.symbols}
        names: dict[str, Expr] = {name: variables[kind][index] for name, (kind, index) in self.exprs.items()}
        return parse_expression(source, names)

    def read_only(self, statement: list[cpp.Token], words: list[str]) -> bool:
        """A statement that reads maps only through `ToString(map)`, such as `EXPECT_EQ(ToString(map), before)`."""
        uses = [index for index, word in enumerate(words) if word in self.maps and statement[index].kind == "name"]
        return bool(uses) and all(words[index - 2 : index] == ["ToString", "("] for index in uses)

    def other(self, statement: list[cpp.Token], words: list[str]) -> None:
        """Any other statement: each map it names went through an operation, and an assignment target is a new map."""
        target = None
        for index in range(1, len(words) - 1):
            if words[index] == "=" and words[index + 1] != "=" and words[index - 1] not in "=!<>":
                target = index - 1 if statement[index - 1].kind == "name" else None
                break
        for index, word in enumerate(words):
            if word in self.maps and statement[index].kind == "name" and index != target:
                self.flush(word)
                self.maps[word].ops.append((operation(statement, words, index), None))
        if target is not None:
            self.finish(words[target])
            self.maps[words[target]] = Tracked(None, statement[0].line, parsed=False)

    def flush(self, name: str) -> None:
        """Adds the check of a map whose `Simplify` calls all returned false, when no expected map followed."""
        tracked = self.maps[name]
        if tracked.map is None or not tracked.ops or any(op != ("Simplify", False) for op in tracked.ops):
            return
        if tracked.map.empty:
            self.skip(tracked.line, KNOWN_EMPTY)
        else:
            self.simplified(tracked.map, tracked.map, tracked.line)
        tracked.ops, tracked.used = [], True

    def finish(self, name: str) -> None:
        """Ends the life of a map variable: a map from `Parse` that entered no claim is a skipped case."""
        if name not in self.maps:
            return
        self.flush(name)
        tracked = self.maps.pop(name)
        if not tracked.parsed or tracked.used:
            return
        others = [op for op, _expected in tracked.ops if op != "Simplify"]
        if others:
            self.skip(tracked.line, OTHER_OPERATION, others[0])
        elif tracked.ops:
            self.skip(tracked.line, NO_EXPECTED_MAP)
        else:
            self.skip(tracked.line, OTHER_OPERATION, "no operation")


def binding(statement: list[cpp.Token], words: list[str]) -> tuple[str, Expr | None] | None:
    """What `name = CreateSymbolicVariable(i, ...)` or `name = CreateSymbolicConstant(c, ...)` binds `name` to.

    XLA prints the variable `i` as `vi`. An argument other than a literal binds `name` to None, an unknown value. Any
    other statement binds nothing.
    """
    if "=" not in words[:3]:
        return None
    at = words.index("=")
    if at == 0 or words[at + 1 : at + 2] == ["="] or len(words) < at + 4 or words[at + 1] not in CREATE:
        return None
    sign = -1 if words[at + 3] == "-" else 1
    number = statement[at + 3 + (sign < 0)]
    if words[at + 2] != "(" or number.kind != "number" or words[at + 4 + (sign < 0)] != ",":
        return words[at - 1], None
    value = sign * int(number.text)
    return words[at - 1], (f"v{value}" if words[at + 1] == "CreateSymbolicVariable" else value)


class CanonicalizeReader:
    """Reads one test of symbolic_expr_test.cc: each `EXPECT_EQ(e.Canonicalize().ToString(), "form")` is a case.

    The case is a simplification without facts: `e` is a C++ expression of the fixture's variables and constants, and
    `form` the expected form in XLA's printed syntax.
    """

    def __init__(self, test: str, line: int, names: dict[str, Expr]) -> None:
        self.test = test
        self.line = line
        self.names = dict(names)
        self.declared: dict[str, str] = {}  # each `SymbolicExpr name = e`, as the text of `e`
        self.cases: list[Case] = []

    def read(self, statements: list[list[cpp.Token]]) -> list[Case]:
        """The cases of the test's statements; one `no Canonicalize check` case when there is none."""
        for statement in statements:
            words = [token.text for token in statement]
            if bound := binding(statement, words):
                name, value = bound
                self.names.pop(name, None)
                if value is not None:
                    self.names[name] = value
            elif words[:1] == ["SymbolicExpr"] and words[2:3] == ["="]:
                self.declared[words[1]] = " ".join(words[3:])
            elif words[:2] == ["EXPECT_EQ", "("] and "Canonicalize" in words:
                self.check(statement)
        if not self.cases:
            self.cases.append(Case(EXPR_FILE, self.line, self.test, skipped=NO_CANONICALIZE))
        return self.cases

    def check(self, statement: list[cpp.Token]) -> None:
        """Adds the case of `EXPECT_EQ(e.Canonicalize().ToString(), "form")`."""
        line = statement[0].line
        arguments = cpp.arguments(statement, 1)
        if len(arguments) != 2 or len(arguments[1]) != 1 or arguments[1][0].kind != "string":
            raise PortError(f"line {line}: EXPECT_EQ of Canonicalize with something other than one string")
        words = [token.text for token in arguments[0]]
        if words[-len(CANONICALIZED) :] != CANONICALIZED:
            raise PortError(f"line {line}: Canonicalize that is not followed by ToString")
        prefix = words[: -len(CANONICALIZED)]
        source = self.declared[prefix[0]] if len(prefix) == 1 and prefix[0] in self.declared else " ".join(prefix)
        before, after = parse_expression(source, self.names), parse_expression(arguments[1][0].text)
        try:
            self.cases.append(Case(EXPR_FILE, line, self.test, tuple(result_queries(before, after, ()))))
        except SkipError as error:
            self.cases.append(Case(EXPR_FILE, line, self.test, skipped=str(error)))


def canonicalize_cases(source: list[cpp.Token]) -> list[Case]:
    """The cases of symbolic_expr_test.cc's tests, in file order, over the bindings of its fixture."""
    found = sorted(cpp.tests(source, "TEST_F") + cpp.tests(source, "TEST_P"), key=lambda test: test[1])
    first = next((index for index, token in enumerate(source) if token.text in ("TEST_F", "TEST_P")), len(source))
    fixture: dict[str, Expr] = {}
    for statement in cpp.statements(source[:first]):
        for start, token in enumerate(statement):
            if token.text in CREATE and start >= 2:
                words = [t.text for t in statement[start - 2 :]]
                if (bound := binding(statement[start - 2 :], words)) and bound[1] is not None:
                    fixture[bound[0]] = bound[1]
    result = []
    for name, line, body in found:
        result += CanonicalizeReader(name, line, fixture).read(cpp.statements(body))
    return result


def cases(checkout: pathlib.Path) -> list[Case]:
    """The cases of XLA's indexing-map and symbolic-expression tests in `checkout`, in file order."""
    source = cpp.tokens((checkout / TEST_FILE).read_text())
    result = []
    for name, line, body in cpp.tests(source, "TEST_F"):
        result += TestReader(name, line).read(cpp.statements(body))
    return result + canonicalize_cases(cpp.tokens((checkout / EXPR_FILE).read_text()))


PORT = Port(name="xla-tests", provenance=PROVENANCE, cases=cases)
