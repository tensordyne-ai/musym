# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates Halide's simplifier and bounds tests into the corpus `halide-tests` and Halide's answers.

See bench/CORPORA.md, halide-tests.

The translator reads `test/correctness/simplify.cpp` and
`test/correctness/bounds_internal.cpp` of Halide as text, with a parser of the C++ expressions the tests build: the
operators of `Expr`, `min`, `max`, `clamp`, literals and the constructors of variables and types. It interprets
statements in source order to track name bindings, intervals and alignments in each scope,
and the type of each variable. A loop over a braced list of types runs once per type. A case is one call of a check:
- `check(before, after)` in simplify.cpp: `before` simplifies to `after`. With an alignment scope as third argument,
  the facts are the alignment of each variable of the case. `check_in_bounds(before, after, scope)`: the facts are the
  interval of each variable of the case. `check_with_assumptions(before, after, {facts})`: the facts are the list.
- `check(scope, e, min, max)` and `check_constant_bound([scope,] e, min, max)` in bounds_internal.cpp: the bounds of
  `e` under the intervals of the scope and the ranges of the `Param`s in `e`.
Each test function, and `main`, is a test; the helpers that define the checks are not.

The queries of a case:
- Two integer expressions: `base.simplification`, `prove before == after` with `True` and `canon before` with
  `after`. A case whose two expressions print alike claims no simplification and is skipped (`unchanged`): Halide
  leaves `before` as it is, or the test asserts a tautology such as `check(a, simplify(a))`.
- A relation and `const_true()` or `const_false()`: `prove before` with `True` or `False`.
- An integer expression and `simplify(e)`: `prove before == e` with `True`, and `canon before` only when `e` is a
  literal; the test claims that both simplify alike.
- Two formulas, each a conjunction of relations, or each a disjunction: their equivalence, as one `prove` with `True`
  per relation of each side, under the facts and the relations of the other side. For disjunctions, both sides are
  negated first. A relation that is one of its own facts is left out.
- Bounds with an integer or infinite end each: `range e` with `lo,hi`. Bounds with a symbolic end: `prove min <= e`
  and `prove e <= max` with `True`, one per finite end. A relation with bounds `true, true` or `false, false`:
  `prove e` with `True` or `False`. `abs(e)`, an unsigned value in Halide, with bounds that are unsigned literals,
  such as `u32(2)`: `range abs(e)`, since `abs` of a signed integer of 32 bits or more fits its unsigned type.

Facts: an interval `Interval(a, b)` of `x` becomes `a <= x` and `x <= b`, without an infinite end; an alignment
`ModulusRemainder(m, r)` of `x` becomes `mod(x, m) == r`, or `x == r` for `m == 0`. A fact `!(a < b)` becomes
`b <= a`. `Param::set_range(a, b)` is the interval `[a, b]` of the parameter.

Semantics, verified in Halide at `ac9f247`:
- `/` and `%` of integers are Euclidean, and dividing by zero gives zero (`div_imp` and `mod_imp` and their comment
  in src/IROperator.h; the comment of `operator/`). For a divisor `d > 0`, `a / d` is `floordiv(a, d)` and `a % d` is
  `mod(a, d)`; for `d < 0`, `a / d` is `-floordiv(a, -d)` and `a % d` is `mod(a, -d)`. The sign of a divisor is known
  when it is a literal, or when an interval computed from the facts excludes zero. A case with a divisor of unknown
  sign produces separate queries under `d > 0` and `d < 0`. If the facts already rule out one sign, `sign_splits`
  uses only the other. The port excludes zero because Halide defines `x / 0` as 0. It skips cases with more than
  `MOST_SPLIT_DIVISORS` such divisors (`divisor sign`) and divisions by literal zero (`zero divisor`).
- `clamp(a, lo, hi)` is `max(min(a, hi), lo)` (`clamp` in src/IROperator.cpp).
- `Var` is a 32-bit signed integer (src/Var.h), and so is `Param<int>`; `Int(32)` and `Int(64)` variables are signed,
  and the simplifier assumes that they do not overflow (`no_overflow_int` in src/Simplify_Internal.h), so they become
  unbounded integers. An `Interval` holds both its ends (src/Interval.h). A `ModulusRemainder(m, r)` holds the `x`
  with `x == m*y + r` for some `y` (src/ModulusRemainder.h).
- `+`, `-`, `*`, `min` and `max` are the same. A C++ expression of `int` literals only, such as `1 << 24`, is
  evaluated as C++ does; `Expr(7) / 3` is Halide's division.

Skipped cases, by reason:
- `statement`: a check of statements (`Stmt`), or of boxes of statements.
- `vector`: a vector type or a vector operation (`ramp`, `broadcast`, shuffles, `Load`).
- `float`: a floating-point value.
- `other type`: an unsigned or narrow integer type, a handle or a type left to a template.
- `cast`: a cast or reinterpretation between types.
- `select`: `select` or `if_then_else`.
- `boolean`: a boolean variable, a comparison of booleans or a formula that is neither a conjunction nor a disjunction
  of relations.
- `bitwise`: `&`, `|`, `^`, `~`, `<<` or `>>` of Halide expressions.
- `call`: a call musym has no operator for, such as `likely`, `require` or `print`, or `abs` other than as the
  bounded expression of a check.
- `let`: a `Let` expression.
- `type limit`: the extremes of a type, such as `Int(32).max()`.
- `divisor sign`, `zero divisor`: see Semantics.
- `unchanged` (`base.UNCHANGED`): the expected expression prints as the one before.
- `unreachable`: Halide answers `unreachable()`, which says the facts contradict each other.
- `no claim`: the bounds of a relation are `false, true`, or both bounds are infinite.
- `loop`: a check in a loop other than one over a list of types, or of a variable that such a loop assigns to.
- `other construct`: a check that is not a statement of its own, or of a value the translator does not know.
"""

import dataclasses
import pathlib
import re
from collections.abc import Callable, Iterator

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
    simplification,
    text,
)

REPOSITORY = "https://github.com/halide/Halide"
COMMIT = "ac9f247583a633bd64e4b828d9bdcd4ffd952ce8"
COPYRIGHT = "Copyright (c) 2012-2020 MIT CSAIL, Google, Facebook, Adobe, NVIDIA CORPORATION, and other contributors."
LICENSE = "LICENSE.txt"
LICENSE_SHA256 = "f8dfa0ece6635d3c5b8c65120e6c3aa94a80df77e023f24df35570b70f79ebfc"
SIMPLIFY_FILE = "test/correctness/simplify.cpp"
BOUNDS_FILE = "test/correctness/bounds_internal.cpp"
PROVENANCE = Provenance(
    project="Halide",
    repository=REPOSITORY,
    commit=COMMIT,
    files={
        SIMPLIFY_FILE: "4f88cc93b14e48cd0dc01ba0de5e9e022940c060b4c8c2744d47c14369d0ee01",
        BOUNDS_FILE: "cf98d01cdab3d49b92703f0cd181c1752e64469d7f11f6f6c17d2766e19fe5ef",
        LICENSE: LICENSE_SHA256,
    },
    spdx="MIT",
    copyright=COPYRIGHT,
    licenses=(LICENSE,),
)

STATEMENT = "statement"
VECTOR = "vector"
FLOAT = "float"
OTHER_TYPE = "other type"
CAST = "cast"
SELECT = "select"
BOOLEAN = "boolean"
BITWISE = "bitwise"
CALL = "call"
LET = "let"
TYPE_LIMIT = "type limit"
DIVISOR_SIGN = "divisor sign"
ZERO_DIVISOR = "zero divisor"
UNREACHABLE = "unreachable"
NO_CLAIM = "no claim"
LOOP = "loop"
OTHER_CONSTRUCT = "other construct"


class SkipError(Exception):
    """A case that the corpus cannot state; its message is the reason."""


# ---------------------------------------------------------------------------------------------------------------------
# C++ expressions as Halide writes them: a tree of nodes, without meaning yet.

OPERATORS = ("&&", "||", "<=", ">=", "==", "!=", "->", "::", "<<", ">>")
BINARY = {
    "||": 1,
    "&&": 2,
    "|": 3,
    "^": 4,
    "&": 5,
    "==": 6,
    "!=": 6,
    "<": 7,
    "<=": 7,
    ">": 7,
    ">=": 7,
    "<<": 8,
    ">>": 8,
    "+": 9,
    "-": 9,
    "*": 10,
    "/": 10,
    "%": 10,
}
# The C++ types of a C-style cast, such as `(int32_t)0x80000000`.
C_TYPES = {
    "int",
    "unsigned",
    "long",
    "short",
    "char",
    "bool",
    "float",
    "double",
    "size_t",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "float16_t",
}
# Names that take template arguments: `cast<float>(x)`.
TEMPLATES = {
    "cast",
    "halide_type_of",
    "type_of",
    "saturating_cast",
    "reinterpret",
    "Param",
    "Buffer",
    "Scope",
    "ScopedBinding",
    "vector",
    "map",
    "make_const",
    "Wild",
    "WildConst",
    "as",
    "numeric_limits",
}


@dataclasses.dataclass(frozen=True)
class Node:
    """A C++ expression: a number, float, string, name, call, method, member, unary, binary, cast, braces or index.

    A call's `text` is the callee's qualified name and `template` its template arguments; a method's first argument
    is its object; a cast's `text` is the C++ type.
    """

    kind: str
    text: str = ""
    args: tuple["Node", ...] = ()
    template: str = ""
    line: int = 0


class ExpressionParser:
    """Parses one C++ expression from tokens that `cpp.tokens_with_operators(source, OPERATORS)` read."""

    def __init__(self, tokens: list[cpp.Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self, offset: int = 0) -> cpp.Token | None:
        """The token `offset` places ahead, or None past the end."""
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def is_next(self, text: str, offset: int = 0) -> bool:
        """Whether the token `offset` places ahead is the punctuation or name `text`."""
        token = self.peek(offset)
        return token is not None and token.kind != "string" and token.text == text

    def next(self) -> cpp.Token:
        """Consumes the next token."""
        token = self.peek()
        if token is None:
            raise PortError(f"line {self.tokens[-1].line if self.tokens else 0}: unexpected end of expression")
        self.position += 1
        return token

    def expect(self, text: str) -> None:
        """Consumes `text`, or fails."""
        token = self.next()
        if token.text != text or token.kind == "string":
            raise PortError(f"line {token.line}: expected {text!r}, not {token.text!r}")

    def whole(self) -> Node:
        """An expression that spans all tokens."""
        result = self.expression()
        if self.peek() is not None:
            token = self.next()
            raise PortError(f"line {token.line}: trailing {token.text!r}")
        return result

    def expression(self, precedence: int = 0) -> Node:
        """A binary expression whose operators bind tighter than `precedence`, left-associative."""
        left = self.unary()
        while True:
            token = self.peek()
            if token is None or token.kind != "punctuation" or BINARY.get(token.text, 0) <= precedence:
                return left
            self.position += 1
            left = Node("binary", token.text, (left, self.expression(BINARY[token.text])), line=token.line)

    def unary(self) -> Node:
        """A prefix operator applied to a unary expression, or a postfix expression."""
        token = self.peek()
        if token is not None and token.kind == "punctuation" and token.text in ("-", "+", "!", "~"):
            self.position += 1
            return Node("unary", token.text, (self.unary(),), line=token.line)
        return self.postfix(self.primary())

    def postfix(self, node: Node) -> Node:
        """Calls, method calls, members and subscripts after a primary expression."""
        while True:
            if self.is_next("("):
                node = Node("call", node.text, self.arguments(")"), node.template, node.line)
            elif self.is_next(".") or self.is_next("->"):
                self.position += 1
                name = self.next().text
                if name in TEMPLATES and self.is_next("<"):
                    self.template()
                if self.is_next("("):
                    node = Node("method", name, (node, *self.arguments(")")), line=node.line)
                else:
                    node = Node("member", name, (node,), line=node.line)
            elif self.is_next("["):
                self.position += 1
                index = self.expression()
                self.expect("]")
                node = Node("index", "", (node, index), line=node.line)
            else:
                return node

    def arguments(self, close: str) -> tuple[Node, ...]:
        """Comma-separated expressions after an opening bracket, up to `close`."""
        self.position += 1
        result = []
        while not self.is_next(close):
            result.append(self.expression())
            if self.is_next(","):
                self.position += 1
        self.position += 1
        return tuple(result)

    def primary(self) -> Node:  # noqa: C901  # one branch per kind of primary expression
        """A literal, a name, a parenthesized expression, a C-style cast or a braced list."""
        token = self.next()
        if token.kind == "number":
            return self.number(token)
        if token.kind == "string":
            value = token.text
            while (following := self.peek()) is not None and following.kind == "string":
                value += self.next().text
            return Node("string", value, line=token.line)
        if token.kind == "name":
            name, template = token.text, ""
            while True:
                if name.split("::")[-1] in TEMPLATES and self.is_next("<"):
                    template = self.template()
                if not self.is_next("::"):
                    return Node("name", name, template=template, line=token.line)
                self.position += 1
                name += "::" + self.next().text
        if token.text == "(":
            words = []
            while (following := self.peek()) is not None and following.kind == "name" and following.text in C_TYPES:
                words.append(self.next().text)
            if words and self.is_next(")"):
                self.position += 1
                return Node("cast", " ".join(words), (self.unary(),), line=token.line)
            self.position -= len(words)
            result = self.expression()
            self.expect(")")
            return result
        if token.text == "{":
            self.position -= 1
            return Node("braces", "", self.arguments("}"), line=token.line)
        raise PortError(f"line {token.line}: unexpected {token.text!r}")

    def number(self, token: cpp.Token) -> Node:
        """An integer or floating-point literal; its suffix and digits after a point are separate tokens."""
        value = token.text
        if self.is_next("."):
            self.position += 1
            value += "."
            following = self.peek()
            if following is not None and following.kind == "number":
                value += self.next().text
            following = self.peek()
            if following is not None and following.kind == "name" and following.text.lower() in ("f", "l"):
                value += self.next().text
            return Node("float", value, line=token.line)
        following = self.peek()
        if following is not None and following.kind == "name":  # a suffix, an exponent or the rest of a hexadecimal
            value += self.next().text
        if re.fullmatch(r"\d+[eE]\d+[fFlL]?", value):
            return Node("float", value, line=token.line)
        return Node("number", value, line=token.line)

    def template(self) -> str:
        """The template arguments after `<`, as text, up to the matching `>`."""
        self.position += 1
        depth, words = 1, []
        while True:
            token = self.next()
            if token.text == "<":
                depth += 1
            elif token.text in (">", ">>"):
                depth -= len(token.text)
                if depth <= 0:
                    if depth < 0:
                        raise PortError(f"line {token.line}: unbalanced template arguments")
                    return " ".join(words)
            words.append(token.text)


def parse(tokens: list[cpp.Token]) -> Node:
    """The C++ expression that `tokens` hold; a PortError if they hold none."""
    return ExpressionParser(tokens).whole()


def integer_literal(source: str) -> int:
    """The value of a C++ integer literal: decimal or hexadecimal, with an optional suffix; a PortError otherwise."""
    digits = source.rstrip("uUlL")
    try:
        return int(digits, 16) if digits.lower().startswith("0x") else int(digits)
    except ValueError as error:
        raise PortError(f"not an integer literal: {source!r}") from error


# ---------------------------------------------------------------------------------------------------------------------
# Halide's meaning: integer expressions with Euclidean division, and formulas of relations.

# An integer expression is a `base.Expr` whose operations may include `ediv` and `emod`, Halide's Euclidean division
# and remainder, until `lowered` replaces them. A formula is a relation `("rel", op, a, b)`, a connective
# `("and", f, g)`, `("or", f, g)` or `("not", f)`, or a constant `("const", value)`.
type Formula = tuple
NEGATED = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
RELATIONS = set(NEGATED)


def arithmetic(operator: str, a: Expr, b: Expr) -> Expr:
    """`a operator b` for `+`, `-`, `*`, `/` and `%`; Halide's `/` and `%` are `ediv` and `emod`."""
    names = {"+": "+", "-": "-", "*": "*", "/": "ediv", "%": "emod"}
    return Op(names[operator], (a, b))


def negated(expr: Expr) -> Expr:
    """`-expr`: a negative literal for a literal."""
    return -expr if isinstance(expr, int) else Op("neg", (expr,))


def negation(formula: Formula) -> Formula:
    """`!formula` with the negation pushed into the relations: `!(a < b)` is `a >= b`."""
    kind = formula[0]
    if kind == "rel":
        return ("rel", NEGATED[formula[1]], formula[2], formula[3])
    if kind == "const":
        return ("const", not formula[1])
    if kind == "not":
        return formula[1]
    return ("or" if kind == "and" else "and", negation(formula[1]), negation(formula[2]))


def conjuncts(formula: Formula) -> list[Formula] | None:
    """The relations whose conjunction is `formula`, or None when it is not a conjunction of relations or `true`."""
    kind = formula[0]
    if kind == "rel":
        return [formula]
    if kind == "const":
        return [] if formula[1] else None
    if kind == "not":
        return conjuncts(negation(formula[1]))
    if kind == "and":
        left, right = conjuncts(formula[1]), conjuncts(formula[2])
        return None if left is None or right is None else left + right
    return None


# The interval that the facts give an expression: a symbol, or a divisor that a sign split makes positive or negative.
Bounds = dict[Expr, tuple[int | None, int | None]]
# The most divisors of unknown sign that a case splits on: each one doubles its queries at most.
MOST_SPLIT_DIVISORS = 3


def symbols(expr: Expr) -> Iterator[str]:
    """The symbols of `expr`, in order, with repeats."""
    if isinstance(expr, str):
        yield expr
    elif isinstance(expr, Op):
        for arg in expr.args:
            yield from symbols(arg)


def formula_exprs(formula: Formula) -> Iterator[Expr]:
    """The operands of the relations of a formula."""
    if formula[0] == "rel":
        yield from formula[2:]
    elif formula[0] in ("and", "or", "not"):
        for part in formula[1:]:
            yield from formula_exprs(part)


def formula_symbols(formula: Formula) -> Iterator[str]:
    """The symbols of a formula."""
    for expr in formula_exprs(formula):
        yield from symbols(expr)


def bounds_of(facts: list[Formula]) -> Bounds:
    """The interval of each expression that a fact `expr op literal` or `literal op expr` bounds."""
    result: Bounds = {}
    flipped = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
    for fact in facts:
        operator, a, b = fact[1:]
        if isinstance(a, int) and not isinstance(b, int):
            operator, a, b = flipped[operator], b, a
        if isinstance(a, int) or not isinstance(b, int) or operator == "!=":
            continue
        low, high = result.get(a, (None, None))
        if operator in ("==", ">=", ">"):
            bound = b + (operator == ">")
            low = bound if low is None else max(low, bound)
        if operator in ("==", "<=", "<"):
            bound = b - (operator == "<")
            high = bound if high is None else min(high, bound)
        result[a] = (low, high)
    return result


INFINITE = float("inf")


def product(a: float, b: float) -> float:
    """`a * b` of two interval ends, with `0 * inf == 0`."""
    return 0 if a == 0 or b == 0 else a * b


def interval(expr: Expr, bounds: Bounds) -> tuple[float, float]:
    """An interval that holds every value of `expr` where the bounds hold; infinite ends are floats."""
    if isinstance(expr, int):
        return expr, expr
    low, high = computed(expr, bounds) if isinstance(expr, Op) else (-INFINITE, INFINITE)
    known_low, known_high = bounds.get(expr, (None, None))
    return max(low, -INFINITE if known_low is None else known_low), min(
        high, INFINITE if known_high is None else known_high
    )


def computed(expr: Op, bounds: Bounds) -> tuple[float, float]:  # noqa: PLR0911  # one case per operation
    """The interval of an operation from the intervals of its operands."""
    args = [interval(arg, bounds) for arg in expr.args]
    if expr.name == "neg":
        return -args[0][1], -args[0][0]
    if expr.name == "+":
        return args[0][0] + args[1][0], args[0][1] + args[1][1]
    if expr.name == "-":
        return args[0][0] - args[1][1], args[0][1] - args[1][0]
    if expr.name == "*":
        products = [product(a, b) for a in args[0] for b in args[1]]
        return min(products), max(products)
    if expr.name in ("min", "max"):
        pick = min if expr.name == "min" else max
        return pick(arg[0] for arg in args), pick(arg[1] for arg in args)
    if expr.name == "abs":
        low, high = args[0]
        return (0 if low <= 0 <= high else min(abs(low), abs(high))), max(abs(low), abs(high))
    if expr.name == "emod" and isinstance(expr.args[1], int) and expr.args[1] != 0:
        return 0, abs(expr.args[1]) - 1
    if expr.name == "ediv" and args[1][0] > 0:  # a positive divisor keeps the sign of a floor quotient
        return (0 if args[0][0] >= 0 else -INFINITE), (-1 if args[0][1] < 0 else INFINITE)
    return -INFINITE, INFINITE


def lowered(expr: Expr, bounds: Bounds) -> Expr:
    """`expr` with each Euclidean division and remainder in the corpus syntax.

    A SkipError when the bounds do not give a divisor's sign, or the divisor is zero.
    """
    if not isinstance(expr, Op):
        if isinstance(expr, str) and (expr in RESERVED or not expr.isidentifier()):
            raise SkipError(OTHER_CONSTRUCT)
        return expr
    args = tuple(lowered(arg, bounds) for arg in expr.args)
    if expr.name not in ("ediv", "emod"):
        return Op(expr.name, args)
    dividend, divisor = args
    if divisor == 0:
        raise SkipError(ZERO_DIVISOR)
    low, high = interval(expr.args[1], bounds)
    if low > 0:
        return Op("floordiv" if expr.name == "ediv" else "mod", (dividend, divisor))
    if high < 0:
        positive = negated(divisor)
        return negated(Op("floordiv", (dividend, positive))) if expr.name == "ediv" else Op("mod", (dividend, positive))
    raise SkipError(DIVISOR_SIGN)


def divisors(expr: Expr) -> Iterator[Expr]:
    """The divisor of each Euclidean division and remainder of `expr`, inner ones first."""
    if isinstance(expr, Op):
        for arg in expr.args:
            yield from divisors(arg)
        if expr.name in ("ediv", "emod"):
            yield expr.args[1]


def sign_splits(exprs: list[Expr], facts: list[Formula]) -> list[list[Formula]]:
    """The facts that fix the sign of each divisor whose sign `facts` leave open: one list per combination of signs.

    A divisor that can be positive and negative gives `d > 0` and `d < 0`; one that the facts keep nonnegative or
    nonpositive gives only that sign. Zero is never a case: Halide's `x / 0 == 0` is not the corpus's division. The
    divisors are split in order, each under the signs of the ones before, so that `c1 < 0` fixes the sign of `c1 / c0`
    for `c0 > 0`.
    """
    candidates = list(dict.fromkeys(divisor for expr in exprs for divisor in divisors(expr)))

    def branches(index: int, split: list[Formula]) -> Iterator[list[Formula]]:
        if index == len(candidates):
            yield split
            return
        divisor = candidates[index]
        low, high = interval(divisor, bounds_of(facts + split))
        if low > 0 or high < 0:
            yield from branches(index + 1, split)
            return
        signs = [("rel", ">", divisor, 0)] if high > 0 else []
        signs += [("rel", "<", divisor, 0)] if low < 0 else []
        if not signs:
            raise SkipError(ZERO_DIVISOR)
        for sign in signs:
            yield from branches(index + 1, [*split, sign])

    result = list(branches(0, []))
    if len(result) > 1 << MOST_SPLIT_DIVISORS:
        raise SkipError(DIVISOR_SIGN)
    return result


def relations_of(facts: list[Formula]) -> list[Formula]:
    """The relations whose conjunction the facts are; a SkipError when a fact is not a conjunction of relations."""
    relations = []
    for fact in facts:
        parts = conjuncts(fact)
        if parts is None:
            raise SkipError(BOOLEAN)
        relations += parts
    return relations


def relation_text(relation: Formula, bounds: Bounds) -> str:
    """A relation in the corpus syntax."""
    _kind, operator, a, b = relation
    return f"{text(lowered(a, bounds))} {operator} {text(lowered(b, bounds))}"


type Build = Callable[[tuple[str, ...], Bounds], list[Query]]


def stated(exprs: list[Expr], facts: list[Formula], build: Build) -> list[Query]:
    """The queries `build` gives from the facts as corpus relations and their bounds, once per sign split.

    A case with a division by a divisor of unknown sign holds for each sign apart, under the fact that fixes it.
    """
    relations = relations_of(facts)
    queries: list[Query] = []
    for split in sign_splits(exprs + [e for relation in relations for e in relation[2:]], relations):
        bounds = bounds_of(relations + split)
        given = tuple(dict.fromkeys(relation_text(relation, bounds) for relation in relations + split))
        queries += build(given, bounds)
    return list(dict.fromkeys(queries))


def equal_queries(before: Expr, after: Expr, facts: list[Formula], *, canon: bool) -> list[Query]:
    """`prove before == after` with `True`, and `canon before` with `after` when `canon` (`base.simplification`).

    A SkipError `unchanged` when the two print alike.
    """

    def build(given: tuple[str, ...], bounds: Bounds) -> list[Query]:
        old, new = text(lowered(before, bounds)), text(lowered(after, bounds))
        if canon:
            return list(simplification(old, new, given))
        return [Query("prove", f"{old} == {new}", given, "True")] if old != new else []

    queries = stated([before, after], facts, build)
    if not queries:
        raise SkipError(UNCHANGED)
    return queries


def constant_queries(before: Formula, holds: bool, given: tuple[str, ...], bounds: Bounds) -> list[Query]:
    """The queries that state that `before` always holds, or never, under the facts `given`.

    A conjunction always holds when each relation does, and never when its last relation fails under the others. A
    disjunction always holds when its last relation holds where the others fail, and never when each relation fails.
    """
    parts = conjuncts(before)
    if parts:
        texts = [relation_text(part, bounds) for part in parts]
        if holds:
            return [Query("prove", relation, given, "True") for relation in texts]
        return [Query("prove", texts[-1], (*given, *texts[:-1]), "False")]
    failures = conjuncts(negation(before))  # the negation of each disjunct
    if not failures:
        raise SkipError(BOOLEAN)
    if holds:
        others = tuple(relation_text(part, bounds) for part in failures[:-1])
        return [Query("prove", relation_text(negation(failures[-1]), bounds), (*given, *others), "True")]
    return [Query("prove", relation_text(negation(part), bounds), given, "False") for part in failures]


def equivalence_queries(before: Formula, after: Formula, facts: list[Formula]) -> list[Query]:
    """The queries that state `before <=> after` under `facts` (module docstring); a SkipError if none can."""

    def build(given: tuple[str, ...], bounds: Bounds) -> list[Query]:
        if after[0] == "const":
            return constant_queries(before, after[1], given, bounds)
        for left, right in ((before, after), (negation(before), negation(after))):
            old, new = conjuncts(left), conjuncts(right)
            if old is not None and new is not None:
                old_texts = [relation_text(part, bounds) for part in old]
                new_texts = [relation_text(part, bounds) for part in new]
                if old_texts == new_texts:
                    raise SkipError(UNCHANGED)
                queries = [Query("prove", relation, (*given, *old_texts), "True") for relation in new_texts]
                queries += [Query("prove", relation, (*given, *new_texts), "True") for relation in old_texts]
                return [query for query in queries if query.text not in query.facts]
        raise SkipError(BOOLEAN)

    return stated([*formula_exprs(before), *formula_exprs(after)], facts, build)


# ---------------------------------------------------------------------------------------------------------------------
# The values of the C++ names of a test, and the checks of simplify.cpp and bounds_internal.cpp.


@dataclasses.dataclass(frozen=True)
class Other:
    """A value the corpus cannot state, and the reason."""

    reason: str


@dataclasses.dataclass(frozen=True)
class Unsigned(Other):
    """An unsigned value, such as `abs(e)` or `u32(5)`: the corpus states it only as the bounds of a check."""

    expr: Expr = 0


@dataclasses.dataclass(frozen=True)
class Int:
    """A Halide expression of a signed integer type of 32 bits or more."""

    expr: Expr


@dataclasses.dataclass(frozen=True)
class Bool:
    """A Halide boolean expression: a formula of relations."""

    formula: Formula


@dataclasses.dataclass(frozen=True)
class Simplified:
    """`simplify(e)`: what Halide's simplifier makes of `e`, which the corpus knows only when `e` is a literal."""

    value: object


@dataclasses.dataclass(frozen=True)
class CppInt:
    """A C++ integer, which becomes a Halide literal of a signed 32 or 64-bit type when `wide`."""

    value: int
    wide: bool = True


@dataclasses.dataclass(frozen=True)
class HalideType:
    """A Halide type: `int`, `uint`, `float`, `bool`, `handle` or `unknown`, with its bits and lanes."""

    code: str
    bits: int = 32
    lanes: int = 1


@dataclasses.dataclass(frozen=True)
class Infinite:
    """`Interval::neg_inf()` or `Interval::pos_inf()`."""

    sign: int


@dataclasses.dataclass(frozen=True)
class IntervalValue:
    """An `Interval`: each end an `Int`, an `Infinite` or an `Other`."""

    low: object
    high: object


@dataclasses.dataclass(frozen=True)
class Alignment:
    """A `ModulusRemainder`."""

    modulus: int
    remainder: int


@dataclasses.dataclass(frozen=True)
class Values:
    """A braced list of values."""

    items: tuple[object, ...]


@dataclasses.dataclass(frozen=True)
class Text:
    """A string literal."""

    value: str


@dataclasses.dataclass
class ScopeValue:
    """A `Scope<Interval>` or `Scope<ModulusRemainder>`: a stack of values per variable name."""

    entries: dict[str, list[object]] = dataclasses.field(default_factory=dict)

    def push(self, name: str, entry: object) -> None:
        """Binds `name` to `entry` until the matching pop."""
        self.entries.setdefault(name, []).append(entry)

    def pop(self, name: str) -> None:
        """Removes the innermost binding of `name`."""
        stack = self.entries.get(name)
        if not stack:
            raise PortError(f"pop of {name!r}, which the scope does not hold")
        stack.pop()
        if not stack:
            del self.entries[name]


@dataclasses.dataclass
class ParamValue:
    """A `Param<T>`: its value as an expression, and the range `set_range` gave it."""

    value: object
    range: IntervalValue | None = None


TYPE_NAMES = {
    "int": HalideType("int"),
    "int32_t": HalideType("int"),
    "int64_t": HalideType("int", 64),
    "int8_t": HalideType("int", 8),
    "int16_t": HalideType("int", 16),
    "uint8_t": HalideType("uint", 8),
    "uint16_t": HalideType("uint", 16),
    "uint32_t": HalideType("uint", 32),
    "uint64_t": HalideType("uint", 64),
    "bool": HalideType("bool", 1),
    "float": HalideType("float"),
    "double": HalideType("float", 64),
    "float16_t": HalideType("float", 16),
}
TYPE_FUNCTIONS = {"Int": "int", "UInt": "uint", "Float": "float", "Bool": "bool", "Handle": "handle"}
VECTOR_FUNCTIONS = {
    "ramp",
    "broadcast",
    "Ramp::make",
    "Broadcast::make",
    "Shuffle::make",
    "Shuffle::make_slice",
    "Shuffle::make_interleave",
    "Shuffle::make_concat",
    "Shuffle::make_broadcast",
    "Shuffle::make_extract_element",
    "interleave_vectors",
    "concat_vectors",
    "slice",
    "permute_lanes",
    "VectorReduce::make",
    "Load::make",
}
STATEMENT_FUNCTIONS = {
    "not_no_op",
    "Block::make",
    "IfThenElse::make",
    "For::make",
    "LetStmt::make",
    "Evaluate::make",
    "AssertStmt::make",
    "Provide::make",
    "Store::make",
    "Allocate::make",
    "Realize::make",
    "ProducerConsumer::make",
    "Acquire::make",
    "Fork::make",
    "Atomic::make",
}
CAST_FUNCTIONS = {"reinterpret", "Reinterpret::make", "saturating_cast", "lossless_cast"}
# Halide's ConciseCasts, such as `u16(e)`: `cast` to the type they name.
CONCISE_CASTS = {
    f"{letter}{bits}": HalideType(code, bits)
    for letter, code in (("i", "int"), ("u", "uint"), ("f", "float"))
    for bits in (8, 16, 32, 64)
}
CONSTRUCTORS = {"Var", "Expr", "Variable::make", "make_const", "IntImm::make", "UIntImm::make", "FloatImm::make"}
CONSTRUCTORS |= {"cast", "Cast::make"}
TYPE_LIMITS = {"INT64_MIN", "INT64_MAX", "INT32_MIN", "INT32_MAX", "UINT32_MAX", "UINT64_MAX"}


def type_reason(halide_type: HalideType) -> str | None:
    """Why a value of `halide_type` cannot be stated, or None for a signed integer of 32 bits or more."""
    if halide_type.lanes != 1:
        return VECTOR
    if halide_type.code == "int" and halide_type.bits >= 32:  # Halide's no_overflow_int
        return None
    return {"float": FLOAT, "bool": BOOLEAN}.get(halide_type.code, OTHER_TYPE)


def template_type(template: str) -> HalideType:
    """The Halide type of a C++ type name in template arguments, or `unknown`."""
    return TYPE_NAMES.get(template.replace("const ", ""), HalideType("unknown"))


def first_other(*values: object) -> Other | None:
    """The reason of the first of `values` that is an `Other`, as an `Other`: an operation on it states nothing."""
    return next((Other(value.reason) for value in values if isinstance(value, Other)), None)


def as_int(value: object) -> Int | Other:
    """`value` as a Halide integer expression: a C++ integer becomes a literal."""
    if isinstance(value, Int | Other):
        return value
    if isinstance(value, CppInt):
        return Int(value.value) if value.wide else Other(OTHER_TYPE)
    if isinstance(value, Bool):
        return Other(BOOLEAN)
    return Other(OTHER_CONSTRUCT)


def as_bool(value: object) -> Bool | Other:
    """`value` as a Halide boolean expression."""
    if isinstance(value, Bool | Other):
        return value
    return Other(BOOLEAN)


def cpp_arithmetic(operator: str, a: int, b: int) -> int:  # one case per operator
    """`a operator b` as C++ computes it on integers: `/` and `%` truncate."""
    if operator in ("/", "%"):
        if b == 0:
            raise PortError("C++ division by zero")
        quotient = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        return quotient if operator == "/" else a - b * quotient
    operations: dict[str, Callable[[int, int], int]] = {
        "+": lambda x, y: x + y,
        "-": lambda x, y: x - y,
        "*": lambda x, y: x * y,
        "<<": lambda x, y: x << y,
        ">>": lambda x, y: x >> y,
        "&": lambda x, y: x & y,
        "|": lambda x, y: x | y,
        "^": lambda x, y: x ^ y,
        "&&": lambda x, y: int(bool(x) and bool(y)),
        "||": lambda x, y: int(bool(x) or bool(y)),
        "<": lambda x, y: int(x < y),
        "<=": lambda x, y: int(x <= y),
        ">": lambda x, y: int(x > y),
        ">=": lambda x, y: int(x >= y),
        "==": lambda x, y: int(x == y),
        "!=": lambda x, y: int(x != y),
    }
    return operations[operator](a, b)


class Environment:
    """The C++ names of a block and its enclosing blocks."""

    def __init__(self, parent: "Environment | None" = None) -> None:
        self.parent = parent
        self.names: dict[str, object] = {}

    def lookup(self, name: str) -> object | None:
        """The value of `name`, or None when no block declares it."""
        environment: Environment | None = self
        while environment is not None:
            if name in environment.names:
                return environment.names[name]
            environment = environment.parent
        return None

    def assign(self, name: str, value: object) -> None:
        """Gives `name` a new value in the block that declares it, or declares it here."""
        environment: Environment | None = self
        while environment is not None:
            if name in environment.names:
                environment.names[name] = value
                return
            environment = environment.parent
        self.names[name] = value

    def values(self) -> Iterator[object]:
        """Every value visible here, innermost first."""
        environment: Environment | None = self
        while environment is not None:
            yield from environment.names.values()
            environment = environment.parent


class Evaluator:
    """The Halide value of a C++ expression under an environment."""

    def __init__(self, environment: Environment) -> None:
        self.environment = environment

    def value(self, node: Node) -> object:  # noqa: C901, PLR0911  # one case per kind of node
        """The value of `node`."""
        if node.kind == "number":
            return CppInt(integer_literal(node.text))
        if node.kind == "float":
            return Other(FLOAT)
        if node.kind == "string":
            return Text(node.text)
        if node.kind == "name":
            return self.name(node.text)
        if node.kind == "unary":
            return self.unary(node.text, self.value(node.args[0]))
        if node.kind == "binary":
            return self.binary(node.text, self.value(node.args[0]), self.value(node.args[1]))
        if node.kind == "call":
            return self.call(node)
        if node.kind == "method":
            return self.method(node)
        if node.kind == "cast":
            return self.c_cast(node.text, self.value(node.args[0]))
        if node.kind == "braces":
            return Values(tuple(self.value(arg) for arg in node.args))
        return Other(OTHER_CONSTRUCT)

    def name(self, name: str) -> object:
        """A name of the environment, a literal or a constant of Halide."""
        value = self.environment.lookup(name)
        if isinstance(value, ParamValue):
            return value.value
        if value is not None:
            return value
        if name in ("true", "false"):
            return CppInt(int(name == "true"))
        if name in TYPE_LIMITS:
            return Other(TYPE_LIMIT)
        return Other(OTHER_CONSTRUCT)

    def unary(self, operator: str, operand: object) -> object:
        """A prefix operator."""
        if isinstance(operand, Other):
            return Other(operand.reason)
        if operator == "+":
            return operand
        if isinstance(operand, CppInt):
            results = {"-": -operand.value, "!": int(not operand.value), "~": ~operand.value}
            return CppInt(results[operator], operand.wide)
        if operator == "-" and isinstance(operand, Int):
            return Int(negated(operand.expr))
        if operator == "!" and isinstance(operand, Bool):
            return Bool(("not", operand.formula))
        return Other(BITWISE if operator == "~" else BOOLEAN)

    def binary(self, operator: str, left: object, right: object) -> object:  # noqa: PLR0911  # one case per class
        """A binary operator: C++'s on two C++ integers, Halide's otherwise."""
        if isinstance(left, CppInt) and isinstance(right, CppInt):
            return CppInt(cpp_arithmetic(operator, left.value, right.value), left.wide and right.wide)
        if other := first_other(left, right):
            return other
        if operator in ("&&", "||"):
            a, b = as_bool(left), as_bool(right)
            if other := first_other(a, b):
                return other
            return Bool(("and" if operator == "&&" else "or", a.formula, b.formula))  # ty: ignore[missing-union-attribute]
        if operator in ("&", "|", "^", "<<", ">>"):
            return Other(BITWISE)
        a, b = as_int(left), as_int(right)
        if other := first_other(a, b):
            return other
        assert isinstance(a, Int)  # noqa: S101  # first_other found no Other
        assert isinstance(b, Int)  # noqa: S101
        if operator in RELATIONS:
            return Bool(("rel", operator, a.expr, b.expr))
        return Int(arithmetic(operator, a.expr, b.expr))

    def c_cast(self, c_type: str, operand: object) -> object:
        """A C-style cast: of a C++ integer, a C++ integer of that type; of a Halide value, a cast."""
        target = TYPE_NAMES.get(c_type, HalideType("unknown"))
        if isinstance(operand, CppInt) and target.code in ("int", "uint"):
            value = operand.value % (1 << target.bits)
            if target.code == "int" and value >= 1 << (target.bits - 1):
                value -= 1 << target.bits
            return CppInt(value, type_reason(target) is None)
        return Other(FLOAT if target.code == "float" else CAST)

    def halide_type(self, node: Node) -> HalideType | Other:
        """The Halide type that `node` names."""
        value = self.value(node)
        return value if isinstance(value, HalideType | Other) else Other(OTHER_CONSTRUCT)

    def call(self, node: Node) -> object:  # noqa: C901, PLR0911, PLR0912  # one case per function
        """A call of a function, a constructor or a lambda."""
        name, args = node.text.removeprefix("Halide::").removeprefix("Internal::"), node.args
        short = name.split("::")[-1]
        if isinstance(self.environment.lookup(name), Other):
            return Other(CALL)  # a lambda of the test
        if name in C_TYPES and len(args) == 1:
            return self.c_cast(name, self.value(args[0]))
        if name == "simplify" and len(args) == 1:
            return Simplified(self.value(args[0]))
        if name in ("make_one", "make_zero") and len(args) == 1:
            return self.converted(self.halide_type(args[0]), CppInt(int(name == "make_one")))
        if name.startswith("std::numeric_limits"):
            return Other(TYPE_LIMIT)
        if name in TYPE_FUNCTIONS:
            values = [self.value(arg) for arg in args]
            if not all(isinstance(value, CppInt) for value in values):
                return Other(OTHER_CONSTRUCT)
            numbers = [value.value for value in values]  # ty: ignore[missing-attribute]
            bits = numbers[0] if numbers else (1 if name == "Bool" else 64)
            return HalideType(TYPE_FUNCTIONS[name], bits, numbers[1] if len(numbers) > 1 else 1)
        if name in ("halide_type_of", "type_of", "Halide::type_of"):
            return template_type(node.template)
        if name in CONSTRUCTORS:
            return self.constructed(node, name)
        if name in CONCISE_CASTS and len(args) == 1:
            return self.converted(CONCISE_CASTS[name], self.value(args[0]))
        if name == "abs" and len(args) == 1:
            operand = as_int(self.value(args[0]))
            return Unsigned(CALL, Op("abs", (operand.expr,))) if isinstance(operand, Int) else Other(operand.reason)
        if name in ("min", "max", "clamp"):
            values = [as_int(self.value(arg)) for arg in args]
            if other := first_other(*values):
                return other
            exprs = [value.expr for value in values]  # ty: ignore[missing-union-attribute]
            if name == "clamp":
                return Int(Op("max", (Op("min", (exprs[0], exprs[2])), exprs[1])))
            result = exprs[0]
            for expr in exprs[1:]:
                result = Op(name, (result, expr))
            return Int(result)
        if name in ("const_true", "const_false"):
            return Bool(("const", name == "const_true"))
        if name == "make_bool" and args:
            value = self.value(args[0])
            return Bool(("const", bool(value.value))) if isinstance(value, CppInt) else Other(BOOLEAN)
        if name == "Interval":
            if not args:
                return IntervalValue(Infinite(-1), Infinite(1))
            return IntervalValue(*(self.end(self.value(arg)) for arg in args))
        if name in ("Interval::pos_inf", "Interval::neg_inf"):
            return Infinite(1 if short == "pos_inf" else -1)
        if name == "Interval::everything":
            return IntervalValue(Infinite(-1), Infinite(1))
        if name == "ModulusRemainder":
            values = [self.value(arg) for arg in args]
            if all(isinstance(value, CppInt) for value in values) and len(values) == 2:
                return Alignment(values[0].value, values[1].value)  # ty: ignore[missing-attribute]
            return Other(OTHER_CONSTRUCT)
        if name in ("select", "Select::make", "if_then_else"):
            return Other(SELECT)
        if name in VECTOR_FUNCTIONS or name.startswith("Shuffle::"):
            return Other(VECTOR)
        if name in STATEMENT_FUNCTIONS:
            return Other(STATEMENT)
        if name in CAST_FUNCTIONS:
            return Other(CAST)
        if name == "Let::make":
            return Other(LET)
        if name == "unreachable":
            return Other(UNREACHABLE)
        return Other(CALL)

    def constructed(self, node: Node, name: str) -> object:  # noqa: PLR0911  # one case per constructor
        """A variable, a literal or a cast: `Var`, `Expr`, `Variable::make`, `make_const` and `cast`."""
        args = node.args
        if name == "Var":
            if not args:
                return Other(OTHER_CONSTRUCT)
            label = self.value(args[0])
            return Int(label.value) if isinstance(label, Text) else Other(OTHER_CONSTRUCT)
        if name == "Expr":  # a C++ integer becomes a Halide literal, on which Halide's operators act
            value = self.value(args[0]) if args else Other(OTHER_CONSTRUCT)
            return as_int(value) if isinstance(value, CppInt) else value
        if name == "Variable::make":
            variable_type, label = self.halide_type(args[0]), self.value(args[1])
            if isinstance(variable_type, Other):
                return variable_type
            if not isinstance(label, Text):
                return Other(OTHER_CONSTRUCT)
            reason = type_reason(variable_type)
            return Other(reason) if reason else Int(label.value)
        if name in ("make_const", "IntImm::make", "UIntImm::make", "FloatImm::make", "cast", "Cast::make"):
            if name == "cast" and node.template:
                target: HalideType | Other = template_type(node.template)
                operand = self.value(args[0])
            else:
                target, operand = self.halide_type(args[0]), self.value(args[1])
            return self.converted(target, operand)
        return Other(CALL)

    def converted(self, target: HalideType | Other, operand: object) -> object:
        """`cast(target, operand)` or `make_const(target, operand)`: a literal stays one when the type holds it."""
        if isinstance(target, Other):
            return target
        if other := first_other(operand):
            return other
        literal = operand.value if isinstance(operand, CppInt) else operand.expr if isinstance(operand, Int) else None
        reason = type_reason(target)
        unsigned = target.code == "uint" and target.lanes == 1
        if unsigned and isinstance(literal, int) and 0 <= literal < 1 << target.bits:
            return Unsigned(CAST, literal)
        if reason is not None:
            return Other(FLOAT if reason == FLOAT else (CAST if reason == OTHER_TYPE else reason))
        if isinstance(literal, int) and -(1 << (target.bits - 1)) <= literal < 1 << (target.bits - 1):
            return Int(literal)
        return Other(CAST)

    def end(self, value: object) -> object:
        """An end of an interval: an `Int`, an `Infinite` or an `Other`."""
        return value if isinstance(value, Infinite) else as_int(value)

    def method(self, node: Node) -> object:
        """A method call: the extremes of a type, a type with other lanes, or something the corpus cannot state."""
        subject = self.value(node.args[0])
        if isinstance(subject, HalideType):
            if node.text in ("max", "min"):
                return Other(TYPE_LIMIT)
            if node.text == "with_lanes":
                lanes = self.value(node.args[1])
                if isinstance(lanes, CppInt):
                    return dataclasses.replace(subject, lanes=lanes.value)
            if node.text == "element_of":
                return dataclasses.replace(subject, lanes=1)
        if isinstance(subject, Other):
            return Other(subject.reason)
        return Other(OTHER_CONSTRUCT)


def functions(source: list[cpp.Token]) -> list[tuple[str, int, list[cpp.Token]]]:
    """The name, line and body of each function defined at namespace scope, in file order."""
    found = []
    index = 0
    while index < len(source):
        token = source[index]
        if token.text == "namespace":
            while index < len(source) and source[index].text != "{":
                index += 1
            index += 1  # into the namespace's block
            continue
        if token.text == "{":
            index = cpp.closing(source, index) + 1
            continue
        if token.kind == "name" and index + 1 < len(source) and source[index + 1].text == "(":
            end = cpp.closing(source, index + 1)
            body = end + 1 + (end + 1 < len(source) and source[end + 1].text == "const")
            if body < len(source) and source[body].text == "{":
                body_end = cpp.closing(source, body)
                found.append((token.text, token.line, source[body + 1 : body_end]))
                index = body_end + 1
                continue
            index = end + 1
            continue
        index += 1
    return found


def interval_facts(name: str, entry: object) -> list[Formula]:
    """The facts that an interval or alignment of the variable `name` states; a SkipError if it cannot."""
    if isinstance(entry, Other):
        raise SkipError(entry.reason)
    if isinstance(entry, Alignment):
        if entry.modulus == 0:
            return [("rel", "==", name, entry.remainder)]
        if entry.modulus == 1:
            return []
        modulus = abs(entry.modulus)
        return [("rel", "==", Op("emod", (name, modulus)), entry.remainder % modulus)]
    if not isinstance(entry, IntervalValue):
        raise SkipError(OTHER_CONSTRUCT)
    ends = []
    for end in (entry.low, entry.high):
        if isinstance(end, Other):
            raise SkipError(end.reason)
        ends.append(end.expr if isinstance(end, Int) else None)
    low, high = ends
    if low is not None and low == high:
        return [("rel", "==", name, low)]
    return [
        *([("rel", "<=", low, name)] if low is not None else []),
        *([("rel", "<=", name, high)] if high is not None else []),
    ]


def value_symbols(*values: object) -> list[str]:
    """The distinct symbols of integer, unsigned and boolean values, in order."""
    found: list[str] = []
    for value in values:
        if isinstance(value, Int | Unsigned):
            found += symbols(value.expr)
        elif isinstance(value, Bool):
            found += formula_symbols(value.formula)
    return list(dict.fromkeys(found))


def scope_facts(scope: object, names: list[str]) -> list[Formula]:
    """The facts a scope states about each of `names` it holds, in the scope's order."""
    if not isinstance(scope, ScopeValue):
        raise SkipError(OTHER_CONSTRUCT)
    return [fact for name, stack in scope.entries.items() if name in names for fact in interval_facts(name, stack[-1])]


def simplification_queries(before: object, after: object, facts: list[Formula]) -> list[Query]:
    """The queries of a check that `before` simplifies to `after` under `facts`.

    An `after` of `simplify(e)` claims that both simplify alike: `prove before == e`, and `canon` only when `e` is a
    literal.
    """
    canon = True
    if isinstance(after, Simplified):
        after = after.value
        canon = isinstance(after, CppInt) or (isinstance(after, Int) and isinstance(after.expr, int))
    if other := first_other(before, after):
        raise SkipError(other.reason)
    if isinstance(before, CppInt | Int) and isinstance(after, CppInt | Int):
        old, new = as_int(before), as_int(after)
        if other := first_other(old, new):
            raise SkipError(other.reason)
        return equal_queries(old.expr, new.expr, facts, canon=canon)  # ty: ignore[missing-union-attribute]
    if isinstance(before, Bool) and isinstance(after, Bool):
        return equivalence_queries(before.formula, after.formula, facts)
    raise SkipError(BOOLEAN if isinstance(before, Bool) or isinstance(after, Bool) else OTHER_CONSTRUCT)


def bounds_queries(expr: object, low: object, high: object, facts: list[Formula]) -> list[Query]:
    """The queries of a check that the bounds of `expr` under `facts` are `low` and `high`.

    An unsigned value whose bounds are unsigned literals, such as `abs(x)` with `u32(0)`, is the integer it holds.
    """
    if isinstance(expr, Unsigned) and all(isinstance(end, Unsigned | Infinite) for end in (low, high)):
        expr, low, high = (end if isinstance(end, Infinite) else Int(end.expr) for end in (expr, low, high))  # ty: ignore[missing-attribute]
    if other := first_other(expr, low, high):
        raise SkipError(other.reason)
    if isinstance(expr, Bool):
        if not (isinstance(low, Bool) and isinstance(high, Bool) and low.formula[0] == high.formula[0] == "const"):
            raise SkipError(BOOLEAN)
        if low.formula != high.formula:
            raise SkipError(NO_CLAIM)
        return equivalence_queries(expr.formula, low.formula, facts)
    value = as_int(expr)
    ends = [end if isinstance(end, Infinite) else as_int(end) for end in (low, high)]
    if other := first_other(value, *ends):
        raise SkipError(other.reason)
    if all(isinstance(end, Infinite) for end in ends):
        raise SkipError(NO_CLAIM)
    subject_expr = value.expr  # ty: ignore[missing-union-attribute]
    end_exprs = [None if isinstance(end, Infinite) else end.expr for end in ends]  # ty: ignore[missing-union-attribute]

    def build(given: tuple[str, ...], bounds: Bounds) -> list[Query]:
        subject = text(lowered(subject_expr, bounds))
        texts = [None if end is None else text(lowered(end, bounds)) for end in end_exprs]
        if all(end is None or isinstance(end, int) for end in end_exprs):
            answer = ",".join(end if end is not None else ("-inf", "inf")[index] for index, end in enumerate(texts))
            return [Query("range", subject, given, answer)]
        relations = [f"{texts[0]} <= {subject}" if texts[0] else "", f"{subject} <= {texts[1]}" if texts[1] else ""]
        return [Query("prove", relation, given, "True") for relation in relations if relation]

    return stated([subject_expr, *(end for end in end_exprs if end is not None)], facts, build)


# A check: the queries of its argument values, under the environment of the call; a SkipError when it has none.
type Check = Callable[[list[object], Environment], list[Query]]


def split_commas(tokens: list[cpp.Token]) -> list[list[cpp.Token]]:
    """`tokens` split at the commas outside brackets."""
    result: list[list[cpp.Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.kind == "punctuation" and token.text in "({[":
            depth += 1
        elif token.kind == "punctuation" and token.text in ")}]":
            depth -= 1
        if token.text == "," and token.kind == "punctuation" and depth == 0:
            result.append([])
        else:
            result[-1].append(token)
    return result


def scope_entry(value: object) -> object:
    """A value pushed to a scope: an interval, from `Interval(...)` or `{a, b}`, or an alignment."""
    if isinstance(value, Values) and len(value.items) == 2:
        return IntervalValue(*(item if isinstance(item, Infinite) else as_int(item) for item in value.items))
    if isinstance(value, IntervalValue | Alignment | Other):
        return value
    return Other(OTHER_CONSTRUCT)


class TestReader:
    """Runs the statements of one test function and collects its cases in the order they run."""

    def __init__(self, file: str, test: str, checks: dict[str, Check]) -> None:
        self.file = file
        self.test = test
        self.checks = checks
        self.cases: list[Case] = []

    def skip(self, line: int, reason: str, detail: str = "") -> None:
        """Adds a skipped case."""
        self.cases.append(Case(self.file, line, self.test, skipped=reason, detail=detail))

    def skip_all(self, tokens: list[cpp.Token], reason: str) -> None:
        """Adds a skipped case for each check that `tokens` call."""
        for index, token in enumerate(tokens[:-1]):
            if token.kind == "name" and token.text in self.checks and tokens[index + 1].text == "(":
                self.skip(token.line, reason)

    def block(self, statements: list[list[cpp.Token]], environment: Environment) -> None:
        """Runs a block's statements; the scope bindings its `ScopedBinding`s made end with it."""
        bindings: list[tuple[ScopeValue, str]] = []
        for statement in statements:
            self.statement(statement, environment, bindings)
        for scope, name in reversed(bindings):
            scope.pop(name)

    def statement(  # one case per kind of statement
        self, tokens: list[cpp.Token], environment: Environment, bindings: list[tuple[ScopeValue, str]]
    ) -> None:
        """Runs one statement."""
        words = [token.text for token in tokens]
        if words[0] == "{":
            self.block(cpp.statements(tokens[1:-1]), Environment(environment))
            return
        if words[0] == "for":
            self.loop(tokens, environment)
            return
        if words[0] in ("if", "while", "do", "switch", "return", "internal_assert", "user_assert"):
            self.skip_all(tokens, OTHER_CONSTRUCT)
            return
        if words[0] in self.checks and words[1] == "(" and cpp.closing(tokens, 1) == len(tokens) - 1:
            self.check(tokens, environment)
            return
        if len(words) > 3 and words[1] == "." and words[2] in ("push", "pop", "set_range") and words[3] == "(":
            self.scope_operation(tokens, environment)
            return
        if len(words) > 2 and words[1] == "=" and tokens[0].kind == "name" and environment.lookup(words[0]) is not None:
            environment.assign(words[0], self.initial(tokens[2:], environment))
            self.skip_all(tokens, OTHER_CONSTRUCT)
            return
        if not self.declaration(tokens, environment, bindings):
            self.skip_all(tokens, OTHER_CONSTRUCT)
            for index in range(1, len(words)):
                if words[index] in (".", "=") and environment.lookup(words[index - 1]) is not None:
                    environment.assign(words[index - 1], Other(OTHER_CONSTRUCT))

    def evaluate(self, tokens: list[cpp.Token], environment: Environment) -> object:
        """The value of an expression's tokens."""
        return Evaluator(environment).value(parse(tokens))

    def initial(self, tokens: list[cpp.Token], environment: Environment) -> object:
        """The value of an initializer, or an `Other` when the parser cannot read it, such as a lambda."""
        try:
            return self.evaluate(tokens, environment)
        except PortError:
            return Other(OTHER_CONSTRUCT)

    def check(self, tokens: list[cpp.Token], environment: Environment) -> None:
        """Adds the case of a check call."""
        line = tokens[0].line
        try:
            values = [self.evaluate(argument, environment) for argument in cpp.arguments(tokens, 1)]
            queries = self.checks[tokens[0].text](values, environment)
        except SkipError as error:
            self.skip(line, str(error))
            return
        self.cases.append(Case(self.file, line, self.test, tuple(queries)))

    def loop(self, tokens: list[cpp.Token], environment: Environment) -> None:
        """`for (Type t : {A, B}) body` runs `body` once per type; any other loop's checks are skipped."""
        end = cpp.closing(tokens, 1)
        header, body = tokens[2:end], tokens[end + 1 :]
        words = [token.text for token in header]
        if len(words) > 3 and words[2] == ":" and words[3] == "{":
            for item in Evaluator(environment).value(parse(header[3:])).items:  # ty: ignore[missing-attribute]
                inner = Environment(environment)
                inner.names[words[1]] = item
                statements = cpp.statements(body[1:-1]) if body[0].text == "{" else [body]
                self.block(statements, inner)
            return
        self.skip_all(body, LOOP)
        for index in range(1, len(body) - 1):
            assigned = body[index - 1]
            starts = index == 1 or body[index - 2].text in (";", "{", "}")
            if body[index].text == "=" and starts and assigned.kind == "name" and environment.lookup(assigned.text):
                environment.assign(assigned.text, Other(LOOP))

    def scope_operation(self, tokens: list[cpp.Token], environment: Environment) -> None:
        """`scope.push(name, entry)`, `scope.pop(name)` or `param.set_range(low, high)`."""
        target = environment.lookup(tokens[0].text)
        values = [self.evaluate(argument, environment) for argument in cpp.arguments(tokens, 3)]
        if isinstance(target, ParamValue) and tokens[2].text == "set_range":
            target.range = IntervalValue(*(Evaluator(environment).end(value) for value in values))
        elif isinstance(target, ScopeValue) and isinstance(values[0], Text):
            if tokens[2].text == "pop":
                target.pop(values[0].value)
            else:
                target.push(values[0].value, scope_entry(values[1]))
        else:
            raise PortError(f"line {tokens[0].line}: unknown {tokens[0].text}.{tokens[2].text}")

    def declaration(  # noqa: C901  # one case per declared type
        self, tokens: list[cpp.Token], environment: Environment, bindings: list[tuple[ScopeValue, str]]
    ) -> bool:
        """Bind the declared names. Return False if `tokens` do not form a declaration."""
        index = 0
        while index < len(tokens) and tokens[index].text in ("const", "constexpr", "static"):
            index += 1
        if index >= len(tokens) or tokens[index].kind != "name":
            return False
        type_name = tokens[index].text
        index += 1
        while index + 1 < len(tokens) and tokens[index].text == "::":
            type_name += "::" + tokens[index + 1].text
            index += 2
        template = ""
        if index < len(tokens) and tokens[index].text == "<":
            parser = ExpressionParser(tokens[index:])
            template = parser.template()
            index += parser.position
        while index < len(tokens) and tokens[index].text in ("&", "*"):
            index += 1
        if index >= len(tokens) or tokens[index].kind != "name" or type_name in self.checks:
            return False
        if type_name == "using":
            return True
        for declarator in split_commas(tokens[index:]):
            name = declarator[0].text
            rest = declarator[1:]
            if rest and rest[0].text == "[":
                rest = rest[cpp.closing(rest, 0) + 1 :]
            if rest and rest[0].text not in ("=", "(", "{"):
                return False
            value = self.declared((type_name, template), rest, environment, bindings)
            environment.names[name] = value
        return True

    def declared(
        self,
        declared_type: tuple[str, str],
        initializer: list[cpp.Token],
        environment: Environment,
        bindings: list[tuple[ScopeValue, str]],
    ) -> object:
        """The value a declarator of the type `(name, template arguments)` gives its name."""
        type_name, template = declared_type
        if type_name == "Stmt":
            return Other(STATEMENT)
        if initializer and initializer[0].text == "=":
            return Other(CALL) if initializer[1].text == "[" else self.initial(initializer[1:], environment)
        arguments = (
            [self.initial(argument, environment) for argument in cpp.arguments(initializer, 0)] if initializer else []
        )
        label = arguments[0].value if arguments and isinstance(arguments[0], Text) else None
        if type_name == "Var":
            return Other(OTHER_CONSTRUCT) if label is None else Int(label)
        if type_name == "Scope":
            return ScopeValue()
        if type_name == "Param":
            reason = type_reason(template_type(template))
            return ParamValue(Other(reason or OTHER_CONSTRUCT) if reason or label is None else Int(label))
        if type_name == "ScopedBinding":
            scope, name = arguments[0], arguments[1]
            if not isinstance(scope, ScopeValue) or not isinstance(name, Text):
                raise PortError("a ScopedBinding of an unknown scope")
            scope.push(name.value, scope_entry(arguments[2]))
            bindings.append((scope, name.value))
        return Other(OTHER_CONSTRUCT)


def param_facts(environment: Environment, names: list[str]) -> list[Formula]:
    """The facts of the ranges of the `Param`s among `names` that the environment holds, innermost first."""
    found: dict[str, list[Formula]] = {}
    for value in environment.values():
        if isinstance(value, ParamValue) and value.range is not None and isinstance(value.value, Int):
            symbol = value.value.expr
            if isinstance(symbol, str) and symbol in names and symbol not in found:
                found[symbol] = interval_facts(symbol, value.range)
    return [fact for name in names for fact in found.get(name, [])]


def check_simplify(values: list[object], _environment: Environment) -> list[Query]:
    """`check(before, after)`, or with an alignment scope."""
    before, after = values[0], values[1]
    facts = scope_facts(values[2], value_symbols(before, after)) if len(values) > 2 else []
    return simplification_queries(before, after, facts)


def check_in_bounds(values: list[object], _environment: Environment) -> list[Query]:
    """`check_in_bounds(before, after, scope)`."""
    before, after, scope = values
    return simplification_queries(before, after, scope_facts(scope, value_symbols(before, after)))


def check_with_assumptions(values: list[object], _environment: Environment) -> list[Query]:
    """`check_with_assumptions(before, after, {facts})`."""
    before, after, assumptions = values
    if not isinstance(assumptions, Values):
        raise SkipError(OTHER_CONSTRUCT)
    facts = []
    for assumption in assumptions.items:
        fact = as_bool(assumption)
        if isinstance(fact, Other):
            raise SkipError(fact.reason)
        facts.append(fact.formula)
    return simplification_queries(before, after, facts)


def check_bounds(values: list[object], environment: Environment) -> list[Query]:
    """`check(scope, e, min, max)`, or `check_constant_bound` with or without the scope."""
    scope, (expr, low, high) = (values[0], values[1:]) if len(values) == 4 else (ScopeValue(), values)
    names = value_symbols(expr, low, high)
    return bounds_queries(expr, low, high, scope_facts(scope, names) + param_facts(environment, names))


def check_box(_values: list[object], _environment: Environment) -> list[Query]:
    """`check_box(boxes, name, min, max)`: a bound of a box that statements touch."""
    raise SkipError(STATEMENT)


SIMPLIFY_CHECKS: dict[str, Check] = {
    "check": check_simplify,
    "check_in_bounds": check_in_bounds,
    "check_with_assumptions": check_with_assumptions,
}
BOUNDS_CHECKS: dict[str, Check] = {"check": check_bounds, "check_constant_bound": check_bounds, "check_box": check_box}
# Helper functions used to build expressions or check results. Exclude these from test discovery.
HELPERS = {
    SIMPLIFY_FILE: {
        "not_no_op",
        "check_is_sio",
        "check",
        "check_in_bounds",
        "interleave_vectors",
        "concat_vectors",
        "slice",
        "permute_lanes",
        "ramp",
        "broadcast",
        "check_inv",
        "check_with_assumptions",
    },
    BOUNDS_FILE: {"simplify", "check", "check_constant_bound", "check_box"},
}


def file_cases(checkout: pathlib.Path, file: str, checks: dict[str, Check]) -> list[Case]:
    """The cases of the test functions of one upstream file, in the order they run within each function."""
    source = cpp.tokens_with_operators((checkout / file).read_text(), OPERATORS)
    result = []
    for name, _line, body in functions(source):
        if name in HELPERS[file]:
            continue
        reader = TestReader(file, name, checks)
        reader.block(cpp.statements(body), Environment())
        result += reader.cases
    return result


def cases(checkout: pathlib.Path) -> list[Case]:
    """The cases of Halide's simplifier and bounds tests in `checkout`, in file order."""
    return file_cases(checkout, SIMPLIFY_FILE, SIMPLIFY_CHECKS) + file_cases(checkout, BOUNDS_FILE, BOUNDS_CHECKS)


PORT = Port(name="halide-tests", provenance=PROVENANCE, cases=cases)
