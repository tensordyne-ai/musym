# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates TVM's arithmetic-analyzer tests into the corpus `tvm-tests` and TVM's answers.

See bench/CORPORA.md, tvm-tests.

The translator uses Python's `ast` to read seven files under `tests/python/sym` in apache/tvm-tirx. It evaluates
test expressions with a model of the `tvm_tirx` constructors, without importing or running the upstream files. A
case is one claim:
- `test_rewrite_simplify.py`: each `TestCase(before, expected, preconditions)` of a `BaseCompare` class, which claims
  that `rewrite_simplify` turns `before` into `expected` under the preconditions.
- `test_const_int_bound.py`: each `TestCase(expr, expected_bounds, known_bounds, constraint)`, a `range` of `expr`, and
  each assertion on a `const_int_bound` of a test function.
- `test_canonical_simplify.py`: each `ck.verify(data, expected)`, which claims that `canonical_simplify` turns `data`
  into `expected` under the constraints of `ck` at that point.
- `test_modular_set.py`: each `modular_set(e)` with its `coeff` and `base` assertions.
- `test_intset.py`: each `ck.verify(data, dmap, expected)`, which claims that `int_set` bounds `data` by `expected`.
- `test_simplify.py`, `test_z3.py`: each `assert analyzer.can_prove(e)`, `assert analyzer.can_prove_equal(a, b)` and
  `assert_structural_equal(analyzer.simplify(e), expected)`.
Any other assertion of a test function is a skipped case, and so is a test function without a claim. A claim in a
nested function, in a `pytest.raises` block or in a branch of an `if` whose condition is not a Python value is skipped.

Construction. An expression is what TVM's simplifier receives: the operators and the functions `floordiv`, `floormod`,
`truncdiv`, `truncmod`, `min`, `max`, `all` and the comparisons fold as `TryConstFold` does when they build a node
(include/tvm/ir/prim/const_fold.h, src/ir/prim/op.cc): two literals fold to one; `x + 0`, `0 + x`, `x - 0`, `x * 1`,
`1 * x` fold to `x`; `x * 0` and `0 * x` to `0`; a division or remainder of `0`, and a division by `1`, to its dividend;
a remainder by `1` to `0`; `min(x, x)` and `max(x, x)` of one object to `x`; `all` drops `True` and folds to `False`.
The node constructors `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `And`, `Or`, `Not`, `Div`, `Mod`, `FloorDiv` and `FloorMod`
fold nothing (src/ir/prim/expr.cc). Python folds an operation of two Python integers before TVM sees it.

The queries of a claim:
- An integer `before` and `after`: `base.simplification`, `prove before == after` and `canon before`, or no query when
  the two print alike.
- A boolean `before` with the result `True`: `prove r` with `True` for each relation `r` of the conjunction `before`,
  or, for a disjunction `d1 or ... or dn`, `prove dn` under the negations of the other disjuncts; `can_prove` alike.
- A boolean `before` with the result `False`: `prove r` with `False` for a relation `r`; for a conjunction
  `c1 and ... and cn`, `prove cn` with `False` under `c1`, ..., `c(n-1)`; for a disjunction, each disjunct.
- In both, a query whose relation is one of its facts or the negation of one is left out (`tautology`). Relations are
  compared as linear comparisons over integers: `0 < x` is `x >= 1`, and `x > y` is `y < x`.
- Two conjunctions `before` and `after` of relations: their equivalence, as `prove a` with `True` under the relations of
  `before` for each relation `a` of `after`, and the converse. A query whose relation text is one of its facts is left
  out.
- A bound `(lo, hi)`: `range expr` with `lo,hi`; an end that the test leaves `None` or sets to `NEG_INF` or `POS_INF`
  is `-inf` or `inf`. `int_set` bounds with an expression at an end: `prove lo <= data` and `prove data <= hi`.
- A modular set `coeff, base`: `prove mod(e, coeff) == base` with `True`, or `prove e == base` for `coeff` 0.
The facts are the preconditions, the known bounds `x >= lo` and `x <= hi`, the constraints of the analyzer at the
claim (`PredicateConstraint` relations, a `RangeConstraint` over `Range(b, e)` as `b <= x` and `x <= e - 1`, a
`BindingConstraint(x, v)` as `x == v`) and the `int_set` domain `[lo, hi]` of each variable. A domain replaces the
analyzer's facts on its variable: `IntervalSetEvaluator` relaxes a variable of the domain map over its domain only
(src/sym/int_set.cc). Each `Var` call is a distinct variable; a second variable with the name of another one in the
same test gets a suffix, `y_1`.

Semantics, from TVM-TIRx at `6569e2a`:
- `floordiv` (`fld`, `//`) and `floormod` (`flm`, `%`) are floor division and its remainder, with the sign of the
  divisor (`floordiv`, `floormod` in src/ir/prim/int_operator.h; `ExprOp.__floordiv__` and `__mod__` in
  python/tvm_tirx/ir/_prim_expr_overload.py): `floordiv(a, b)` and `mod(a, b)`.
- `truncdiv` (`tdiv`) and `truncmod` (`tmod`) build `Div` and `Mod`, C's `/` and `%` (`truncdiv`, `truncmod` in
  int_operator.h and src/ir/prim/op.cc): `truncdiv(a, b)` and `a - b*truncdiv(a, b)`. The corpus syntax has no
  truncating remainder, so a proof about `tmod` also measures whether a reasoner sees through that expansion. `/` on
  two integer expressions raises `div_ambiguity_error`; no test uses it.
- `-e` is `e * -1` (`ExprOp.__neg__`), `min` and `max` are the same.
- A divisor that may be zero: `ConstIntBound` assumes it is not (`AssumeNoZeroDivisor`, src/sym/const_int_bound.cc),
  and the corpus leaves the query undefined there.
- Overflow: the rewrite rules hold for the index types `int32` and `int64` only (`IsIndexType`,
  include/tvm/ir/prim/const_fold.h), on which they assume that signed arithmetic does not overflow
  (rewrite_simplify.cc, the unsigned block of `VisitExpr_(const FloorModObj*)`). A case with another type is skipped.
- `ConstIntBound.NEG_INF` and `POS_INF` are `-(2**63 - 1)` and `2**63 - 1` (python/tvm_tirx/sym/analyzer.py): no bound.
  A known bound at one of them adds no fact, as `BaseCompare.test_const_bounds` does. `ConstIntBound` bounds an
  `int32` variable without a constraint by the type's range; an expected bound at an `int32` limit is skipped.
- `can_prove(e, strength)` at either strength claims that `e` holds; `set_z3_rlimit` and similar settings only make
  fewer claims provable.

Skipped cases, by reason:
- `vector`, `float`, `non-index type` (a `bool`, `int8`, `uint32` and so on), `cast`, `select` (`Select`,
  `if_then_else`), `let`, `bit operation`, `call` (`vscale`, intrinsics, `call_extern`), `tensor`, `type limit`
  (`min_value` or an `int32` limit as a bound): an expression the corpus syntax has no operator or type for.
- `disjunction`: a disjunction that is not a whole claim, or the negation of a conjunction.
- `literal before`: `before`, or the expression of a modular set, is a literal once TVM has built it, so the analysis
  receives no symbol.
- `literal relation`: `before` is a node constructor's comparison of two literals.
- `unchanged`: an expression or relation simplifies to one that prints alike (`base.UNCHANGED`).
- `tautology`: every query of a boolean claim is left out as a tautology.
- `no congruence`: a modular set with `coeff` 1, which holds for every integer.
- `expected failure`: a class marked `pytest.mark.xfail`.
- `expected from the analyzer`: the expected integer expression is itself a `*_simplify` result.
- `bound is the expression`: an `int_set` bound equal to the expression.
- `no bound`: an expected `ConstIntBound` without a finite end, which claims nothing.
- `region bound`: `estimate_region_*_bound`, the bounds of a region over iteration domains.
- `interval set object`: a test of an `IntSet` object, not of an analysis.
- `not provable`: an assertion that the analyzer cannot prove a claim.
- `parametrized`, `generated`, `comprehension`, `loop`: a claim over values of a parameter, a generator or a loop.
- `reserved name`: a variable named like a function of the corpus syntax.
- `other operation`: another assertion or operation; the detail names it.
"""

import ast
import dataclasses
import itertools
import math
import pathlib
import re
from collections.abc import Callable, Iterator, Sequence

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

TEST_DIR = "tests/python/sym"
REWRITE = f"{TEST_DIR}/test_rewrite_simplify.py"
BOUND = f"{TEST_DIR}/test_const_int_bound.py"
CANONICAL = f"{TEST_DIR}/test_canonical_simplify.py"
MODULAR = f"{TEST_DIR}/test_modular_set.py"
INTSET = f"{TEST_DIR}/test_intset.py"
SIMPLIFY = f"{TEST_DIR}/test_simplify.py"
Z3 = f"{TEST_DIR}/test_z3.py"
TEST_FILES = (REWRITE, BOUND, CANONICAL, MODULAR, INTSET, SIMPLIFY, Z3)
PROVENANCE = Provenance(
    project="TVM-TIRx",
    repository="https://github.com/apache/tvm-tirx",
    commit="6569e2a181d686b2e0d1ba36c84786ff7c449c2d",
    files={
        REWRITE: "85f511212909cade35ec895d393df81b9d005d9b4e035c2c5b003b3ef5d1d061",
        BOUND: "987e8c9af1c9b4f39dcd7b5a3a0925aba8d284d07b67faf5e36a48828a8a47dc",
        CANONICAL: "0236e59e008029ebba8d974c59827049e0141c489376ba28d0764c3ca0f1b131",
        MODULAR: "a5b83a4daa519adb93aec551e683491dca5da4e810fcb09138edc929bf0e4905",
        INTSET: "22c1b1bffb818a2a69c897334ce6e1a765bce356501428dd880f7f210a7bfbb3",
        SIMPLIFY: "b0d49daaf9c66fb2a16ed4db4c580458abe9a6b9db6717568492b3101284efa0",
        Z3: "d88672532d37e24f2a63bc52d9c9258dedc111d3c194fb4dd358458c46112ff3",
        "LICENSE": "28ae7e5d6c9f2e86cce69167c1614c90a6eab6d94d44c534c4a7e53ece2f8025",
        "NOTICE": "b6b8e7ee8be210e593b5f5f7af4adf33004f2206b72833e98ea8ce639ec4c9ba",
    },
    spdx="Apache-2.0",
    copyright="Copyright 2026-present The Apache Software Foundation",
    licenses=("LICENSE", "NOTICE"),
)

VECTOR = "vector"
FLOAT = "float"
NON_INDEX = "non-index type"
CAST = "cast"
SELECT = "select"
LET = "let"
BIT = "bit operation"
CALL = "call"
TENSOR = "tensor"
TYPE_LIMIT = "type limit"
DISJUNCTION = "disjunction"
LITERAL = "literal before"
LITERAL_RELATION = "literal relation"
TAUTOLOGY = "tautology"
NO_CONGRUENCE = "no congruence"
EXPECTED_FAILURE = "expected failure"
FROM_ANALYZER = "expected from the analyzer"
BOUND_IS_EXPRESSION = "bound is the expression"
NO_BOUND = "no bound"
REGION = "region bound"
INTERVAL_OBJECT = "interval set object"
NOT_PROVABLE = "not provable"
PARAMETRIZED = "parametrized"
GENERATED = "generated"
COMPREHENSION = "comprehension"
LOOP = "loop"
RESERVED_NAME = "reserved name"
OTHER = "other operation"

# The reasons that a construct in the claim's source text names better.
UNSPECIFIC = {OTHER, PARAMETRIZED, LOOP, GENERATED}

POS_INF = 2**63 - 1  # ConstIntBound.POS_INF
NEG_INF = -POS_INF
INT32_LIMITS = {-(2**31), 2**31 - 1}
INDEX_TYPES = {"int32", "int64"}
# The `tvm_tirx` functions the corpus has no operator for, by the last component of their dotted name.
UNSUPPORTED = {
    "Select": SELECT,
    "if_then_else": SELECT,
    "Cast": CAST,
    "Let": LET,
    "Ramp": VECTOR,
    "Broadcast": VECTOR,
    "vector": VECTOR,
    "vscale": CALL,
    "call_intrin": CALL,
    "call_pure_extern": CALL,
    "call_extern": CALL,
    "LShift": BIT,
    "left_shift": BIT,
    "shift_left": BIT,
    "shift_right": BIT,
    "BitwiseAnd": BIT,
    "BitwiseOr": BIT,
    "BitwiseXor": BIT,
    "bitwise_and": BIT,
    "bitwise_or": BIT,
    "bitwise_xor": BIT,
    "bitwise_not": BIT,
    "min_value": TYPE_LIMIT,
    "TensorLoad": TENSOR,
    "TensorType": TENSOR,
    "FloatImm": FLOAT,
    "check_region_bound": REGION,
    "estimate_region_lower_bound": REGION,
    "estimate_region_upper_bound": REGION,
    "estimate_region_strict_bound": REGION,
    "single_point": INTERVAL_OBJECT,
    "union_lower_bound": INTERVAL_OBJECT,
    "neg_inf": INTERVAL_OBJECT,
    "pos_inf": INTERVAL_OBJECT,
}
BIT_OPERATORS = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)
# The functions that build an operation of the corpus syntax and fold it (`TryConstFold`), by their TVM names.
FOLDING = {
    "floordiv": "floordiv",
    "floormod": "mod",
    "truncdiv": "truncdiv",
    "truncmod": "truncmod",
    "min": "min",
    "max": "max",
}
# The node constructors of these operations, which fold nothing.
NODES = {"FloorDiv": "floordiv", "FloorMod": "mod", "Div": "truncdiv", "Mod": "truncmod"}
OPERATORS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
}
COMPARISONS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}
RELATIONS = {"EQ": "==", "NE": "!=", "LT": "<", "LE": "<=", "GT": ">", "GE": ">="}
NEGATED = {"==": "!=", "!=": "==", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}
CHECKERS = {"CanonicalChecker": "canonical", "IntSetChecker": "intset"}
# Analyzer methods that change only how hard the analyzer tries, or whose result a statement discards.
IGNORED_METHODS = {"set_z3_rlimit", "set_z3_timeout_ms", "set_z3_default_fallback", "can_prove", "rewrite_simplify"}
# Helper functions of the test files that a statement calls for their effect on the test run only.
IGNORED_HELPERS = {"_require_z3"}
# Python names that the test files use and the corpus cannot state.
BUILTINS = ("RuntimeError", "ValueError", "BaseException", "isinstance", "bool", "str", "range", "len")


class SkipError(Exception):
    """A case that the corpus cannot state: `reason` names why, `detail` says more."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class Variable:
    """A `Var`: each call is a distinct variable, with its corpus symbol and type."""

    symbol: str
    dtype: str
    ident: int


@dataclasses.dataclass(frozen=True)
class Tvm:
    """An integer expression of an index type, as the corpus syntax states it."""

    expr: Expr


@dataclasses.dataclass(frozen=True)
class Truth:
    """A boolean literal."""

    value: bool


@dataclasses.dataclass(frozen=True)
class Relation:
    """A comparison of two integer expressions: `==`, `!=`, `<`, `<=`, `>` or `>=`."""

    op: str
    lhs: Expr
    rhs: Expr


@dataclasses.dataclass(frozen=True)
class Logic:
    """`and`, `or` or `not` of booleans."""

    kind: str
    parts: tuple["Boolean", ...]


type Boolean = Truth | Relation | Logic
# Facts are relations; a query states them as text.
type Facts = tuple[Relation, ...]


@dataclasses.dataclass(frozen=True)
class Poison:
    """A name whose value the corpus cannot state; using it skips the case."""

    reason: str
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class Dotted:
    """A module, class or function by its dotted path, such as `tvm_tirx.tirx.floordiv`."""

    path: str

    @property
    def name(self) -> str:
        """The last component of the path."""
        return self.path.rsplit(".", 1)[-1]


@dataclasses.dataclass(frozen=True)
class Interval:
    """A closed interval: a `Range` without its end, or an `IntervalSet`."""

    low: Expr
    high: Expr


@dataclasses.dataclass(frozen=True)
class KnownBound:
    """A `ConstIntBound(min_value, max_value)` that a test builds."""

    min_value: int
    max_value: int


@dataclasses.dataclass(frozen=True)
class Constraint:
    """A constraint of a `ConstraintContext`, as facts."""

    facts: Facts


@dataclasses.dataclass
class Context:
    """A `ConstraintContext`: its constraints, or the reasons why the corpus cannot state them."""

    constraints: list[Constraint | Poison] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Analyzer:
    """An `Analyzer` and the facts of the context it was last synchronized with."""

    facts: Facts | Poison = ()


@dataclasses.dataclass
class Checker:
    """A `CanonicalChecker` or `IntSetChecker` of the tests."""

    kind: str
    analyzer: Analyzer = dataclasses.field(default_factory=Analyzer)
    constraints: Context = dataclasses.field(default_factory=Context)


@dataclasses.dataclass(frozen=True)
class Bound:
    """The result of `const_int_bound`: the expression and the facts it was asked under."""

    expr: Expr
    facts: Facts


@dataclasses.dataclass
class Modular:
    """The result of `modular_set`, and the `coeff` and `base` that the test asserts."""

    expr: Expr
    facts: Facts
    line: int
    coeff: int | None = None
    base: int | None = None


@dataclasses.dataclass(frozen=True)
class Simplified:
    """The result of `simplify`, `rewrite_simplify` or `canonical_simplify` of a value, and the facts it used."""

    value: object
    facts: Facts | Poison


@dataclasses.dataclass(frozen=True)
class Provable:
    """`can_prove(claim)` or `can_prove_equal(a, b)` of an analyzer: the claim and the facts it holds."""

    claim: Boolean
    facts: Facts


@dataclasses.dataclass(frozen=True)
class Method:
    """A method of a value, such as `analyzer.sync_constraint_context`."""

    owner: object
    name: str


@dataclasses.dataclass(frozen=True)
class Helper:
    """A class or function that the test file defines, such as `CanonicalChecker` or `implies`."""

    name: str
    node: ast.FunctionDef | ast.ClassDef


def truncated(a: int, b: int) -> int:
    """`a` divided by `b`, rounded toward zero."""
    quotient = abs(a) // abs(b)
    return quotient if (a >= 0) == (b > 0) else -quotient


def folded(name: str, a: int, b: int) -> int:
    """The literal that an operation of two literals folds to, as `TryConstFold` computes it."""
    if name in ("floordiv", "mod", "truncdiv", "truncmod") and b == 0:
        raise PortError("a literal division by zero")
    operations: dict[str, Callable[[int, int], int]] = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "floordiv": lambda a, b: a // b,
        "mod": lambda a, b: a % b,
        "truncdiv": truncated,
        "truncmod": lambda a, b: a - b * truncated(a, b),
        "min": min,
        "max": max,
    }
    return operations[name](a, b)


def identity_fold(name: str, a: Expr, b: Expr) -> Expr | None:
    """What `TryConstFold` folds `name(a, b)` to when one operand is the literal 0 or 1, or None."""
    if name == "+":
        return b if a == 0 else a if b == 0 else None
    if name == "-":
        return a if b == 0 else None
    if name == "*":
        return b if a == 1 else 0 if a == 0 or b == 0 else a if b == 1 else None
    if name in ("floordiv", "truncdiv"):
        return 0 if a == 0 else a if b == 1 else None
    if name in ("mod", "truncmod"):
        return 0 if a == 0 or b == 1 else None
    return None


def operation(name: str, a: Expr, b: Expr, *, fold: bool = True) -> Expr:
    """The expression `name(a, b)` as TVM builds it; `truncmod` is `a - b*truncdiv(a, b)`.

    With `fold`, two literals and the operands 0 and 1 fold as `TryConstFold` folds them.
    """
    if fold and isinstance(a, int) and isinstance(b, int):
        return folded(name, a, b)
    if fold and (result := identity_fold(name, a, b)) is not None:
        return result
    if name == "truncmod":
        return Op("-", (a, Op("*", (b, Op("truncdiv", (a, b))))))
    return Op(name, (a, b))


def dtype_reason(dtype: str) -> str:
    """Why the corpus cannot state a value of the TVM type `dtype`."""
    if re.search(r"x\d+$", dtype):
        return VECTOR
    if "float" in dtype:
        return FLOAT
    return NON_INDEX


def index(value: object) -> Expr:
    """`value` as an integer expression of an index type; a SkipError for any other value."""
    if isinstance(value, bool):
        raise PortError(f"a Python boolean {value} in an integer expression")
    if isinstance(value, int):
        return value
    if isinstance(value, Tvm):
        return value.expr
    if isinstance(value, Variable):
        if value.dtype not in INDEX_TYPES:
            raise SkipError(dtype_reason(value.dtype), value.dtype)
        return value.symbol
    if isinstance(value, Poison):
        raise SkipError(value.reason, value.detail)
    if isinstance(value, float):
        raise SkipError(FLOAT)
    if isinstance(value, Truth | Relation | Logic):
        raise PortError(f"a boolean {value} in an integer expression")
    raise SkipError(OTHER, type(value).__name__)


def boolean(value: object) -> Boolean:
    """`value` as a boolean; a SkipError or a PortError for any other value."""
    if isinstance(value, Truth | Relation | Logic):
        return value
    if isinstance(value, Poison):
        raise SkipError(value.reason, value.detail)
    if isinstance(value, Variable):
        raise SkipError(dtype_reason(value.dtype), value.dtype)
    raise PortError(f"{value} is not a boolean")


def relation(op: str, a: object, b: object, *, fold: bool = True) -> Boolean:
    """`a op b`; with `fold`, a literal when both sides are literals, as `TryConstFold` folds them."""
    lhs, rhs = index(a), index(b)
    if fold and isinstance(lhs, int) and isinstance(rhs, int):
        results = {"==": lhs == rhs, "!=": lhs != rhs, "<": lhs < rhs, "<=": lhs <= rhs, ">": lhs > rhs}
        return Truth(results.get(op, lhs >= rhs))
    return Relation(op, lhs, rhs)


def conjunction(parts: Sequence[Boolean]) -> Boolean:
    """`all(*parts)` as `logical_and` builds it: a `True` part drops out, a `False` part makes the whole `False`."""
    if any(isinstance(part, Truth) and not part.value for part in parts):
        return Truth(value=False)
    kept = tuple(part for part in parts if not isinstance(part, Truth))
    if not kept:
        return Truth(value=True)
    return kept[0] if len(kept) == 1 else Logic("and", kept)


def relation_text(rel: Relation) -> str:
    """A relation in the corpus syntax."""
    return f"{text(rel.lhs)} {rel.op} {text(rel.rhs)}"


def texts(facts: Sequence[Relation]) -> tuple[str, ...]:
    """Facts as the corpus states them."""
    return tuple(relation_text(fact) for fact in facts)


def symbols(expr: Expr) -> set[str]:
    """The symbols of `expr`."""
    if isinstance(expr, str):
        return {expr}
    if isinstance(expr, int):
        return set()
    return set().union(*(symbols(arg) for arg in expr.args))


def negated(value: Boolean) -> list[Relation]:
    """The relations whose conjunction holds where `value` fails; a SkipError when that is a disjunction."""
    if isinstance(value, Relation):
        return [Relation(NEGATED[value.op], value.lhs, value.rhs)]
    if isinstance(value, Logic) and value.kind == "not":
        return conjuncts(value.parts[0])
    if isinstance(value, Logic) and value.kind == "or":
        return [rel for part in value.parts for rel in negated(part)]
    raise SkipError(DISJUNCTION)


def conjuncts(value: Boolean) -> list[Relation]:
    """The relations of a conjunction; a SkipError if `value` is not one. `True` is the empty conjunction."""
    if isinstance(value, Truth):
        if not value.value:
            raise PortError("a precondition that is false")
        return []
    if isinstance(value, Relation):
        return [value]
    if value.kind == "and":
        return [rel for part in value.parts for rel in conjuncts(part)]
    if value.kind == "not":
        return negated(value.parts[0])
    raise SkipError(DISJUNCTION)


def disjuncts(value: Boolean) -> list[Boolean]:
    """The parts of a disjunction, nested ones flattened; `[value]` for anything else."""
    if isinstance(value, Logic) and value.kind == "or":
        return [part for nested in value.parts for part in disjuncts(nested)]
    return [value]


def linear(expr: Expr) -> dict[str, int]:
    """`expr` as integer coefficients of its atoms, the constant under the key ''.

    An atom is a symbol, or an operation other than `+`, `-`, `neg` and a product with at most one factor that is not a
    literal, keyed by its text.
    """
    if isinstance(expr, int):
        return {"": expr}
    if isinstance(expr, str):
        return {expr: 1}
    if expr.name in ("+", "-", "neg"):
        signs = [-1] if expr.name == "neg" else [1, *([-1] if expr.name == "-" else [1] * (len(expr.args) - 1))]
        result: dict[str, int] = {}
        for sign, arg in zip(signs, expr.args, strict=True):
            for key, value in linear(arg).items():
                result[key] = result.get(key, 0) + sign * value
        return result
    if expr.name == "*":
        others = [arg for arg in expr.args if not isinstance(arg, int)]
        if len(others) <= 1:
            scale = math.prod(arg for arg in expr.args if isinstance(arg, int))
            return {key: scale * value for key, value in linear(others[0] if others else 1).items()}
    return {text(expr): 1}


# A relation as a linear comparison over integers: `<=` or `==` or `!=` with 0, and the coefficients of the difference.
type Normal = tuple[str, tuple[tuple[str, int], ...]]


def normal(rel: Relation) -> Normal:
    """`rel` as `d <= 0`, `d == 0` or `d != 0` over integers, with `d` linear in the atoms of its two sides."""
    difference = linear(rel.lhs)
    for key, value in linear(rel.rhs).items():
        difference[key] = difference.get(key, 0) - value
    if rel.op in (">", ">="):
        difference = {key: -value for key, value in difference.items()}
    if rel.op in ("<", ">"):
        difference[""] = difference.get("", 0) + 1
    items = tuple(sorted((key, value) for key, value in difference.items() if value))
    if rel.op in ("==", "!=") and items and items[-1][1] < 0:
        items = tuple((key, -value) for key, value in items)
    return ("<=" if rel.op not in ("==", "!=") else rel.op, items)


def negation(form: Normal) -> Normal:
    """The normal form of the negation of a relation of normal form `form`."""
    kind, items = form
    if kind != "<=":
        return ("!=" if kind == "==" else "==", items)
    negative = {key: -value for key, value in items}
    negative[""] = negative.get("", 0) + 1
    return ("<=", tuple(sorted((key, value) for key, value in negative.items() if value)))


def tautological(rel: Relation, facts: Sequence[Relation]) -> bool:
    """Whether `rel` is one of `facts` or the negation of one, as linear comparisons over integers."""
    forms = [normal(fact) for fact in facts]
    return normal(rel) in {*forms, *(negation(form) for form in forms)}


def proofs(rels: Sequence[Relation], given: Sequence[Relation], answer: str) -> list[Query]:
    """`prove rel` under `given` with `answer`, for each relation that is not a tautology under `given`."""
    return [Query("prove", relation_text(rel), texts(given), answer) for rel in rels if not tautological(rel, given)]


def always(value: Boolean, given: Facts) -> list[Query]:
    """The queries that say `value` holds wherever `given` does; a SkipError when every one is a tautology."""
    parts = disjuncts(value)
    if len(parts) > 1:
        others = [rel for part in parts[:-1] for rel in negated(part)]
        queries = proofs(conjuncts(parts[-1]), [*given, *others], "True")
    else:
        queries = proofs(conjuncts(value), given, "True")
    if not queries:
        raise SkipError(TAUTOLOGY)
    return queries


def never(value: Boolean, given: Facts) -> list[Query]:
    """The queries that say `value` holds nowhere that `given` holds; a SkipError when every one is a tautology."""
    parts = disjuncts(value)
    if len(parts) > 1:
        queries = []
        for part in parts:
            try:
                queries += never(part, given)
            except SkipError as error:
                if error.reason != TAUTOLOGY:
                    raise
    else:
        rels = conjuncts(value)
        if not rels:
            raise PortError("a claim that True is false")
        queries = proofs(rels[-1:], [*given, *rels[:-1]], "False")
    if not queries:
        raise SkipError(TAUTOLOGY)
    return queries


def equivalent(before: Boolean, after: Boolean, given: Facts) -> list[Query]:
    """The queries that say `before` holds exactly where `after` does, wherever `given` holds."""
    old, new = conjuncts(before), conjuncts(after)
    queries = []
    for rels, premises in ((new, old), (old, new)):
        facts = [*given, *premises]
        stated = texts(facts)
        queries += [
            Query("prove", relation_text(rel), stated, "True") for rel in rels if relation_text(rel) not in stated
        ]
    if not queries:
        raise SkipError(UNCHANGED)
    return queries


def claimed_boolean(before: Boolean, after: Boolean, given: Facts) -> list[Query]:
    """The queries that say a simplifier turns the boolean `before` into `after` under `given`."""
    if isinstance(before, Truth):
        if before != after:
            raise PortError(f"a literal {before} simplified to {after}")
        raise SkipError(LITERAL)
    if isinstance(before, Relation) and isinstance(before.lhs, int) and isinstance(before.rhs, int):
        raise SkipError(LITERAL_RELATION)
    if isinstance(after, Truth):
        return always(before, given) if after.value else never(before, given)
    return equivalent(before, after, given)


def claimed(before: object, after: object, given: Facts) -> list[Query]:
    """The queries that say a simplifier turns `before` into `after` under `given`."""
    if isinstance(after, Simplified):
        if not isinstance(after.value, Truth | Relation | Logic):
            raise SkipError(FROM_ANALYZER)
        after = after.value
    if isinstance(before, Truth | Relation | Logic):
        return claimed_boolean(before, boolean(after), given)
    old, new = index(before), index(after)
    if isinstance(old, int):
        if old != new:
            raise PortError(f"the literal {old} simplified to {text(new)}")
        raise SkipError(LITERAL)
    queries = simplification(text(old), text(new), texts(given))
    if not queries:
        raise SkipError(UNCHANGED)
    return list(queries)


def bound_end(value: object, infinite: str) -> str:
    """An end of an expected `ConstIntBound`: `None`, a sentinel or the type limit of `int64` is infinite."""
    if value is None or value in (NEG_INF, POS_INF):
        return infinite
    end = index(value)
    if not isinstance(end, int):
        raise PortError(f"a symbolic bound {end}")
    if end in INT32_LIMITS:
        raise SkipError(TYPE_LIMIT, str(end))
    return str(end)


def bound_query(expr: Expr, given: Facts, low: object, high: object) -> Query:
    """`range expr` with the expected `ConstIntBound`; a SkipError when neither end is bounded."""
    lo, hi = bound_end(low, "-inf"), bound_end(high, "inf")
    if (lo, hi) == ("-inf", "inf"):
        raise SkipError(NO_BOUND)
    return Query("range", text(expr), texts(given), f"{lo},{hi}")


def domain_facts(symbol: str, interval: Interval) -> list[Relation]:
    """`low <= symbol <= high`; `symbol == low` when the two ends are the same literal."""
    low, high = interval.low, interval.high
    if isinstance(low, int) and low == high:
        return [Relation("==", symbol, low)]
    return [Relation("<=", low, symbol), Relation("<=", symbol, high)]


class Names:
    """The corpus symbols of the variables of one test: a later variable with a taken name gets a suffix."""

    def __init__(self) -> None:
        self.taken: set[str] = set()
        self.counter = itertools.count()

    def variable(self, name: object, dtype: object) -> Variable:
        """A new variable named `name`."""
        if not isinstance(name, str) or not isinstance(dtype, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise PortError(f"Var({name!r}, {dtype!r})")
        if name in RESERVED:
            raise SkipError(RESERVED_NAME, name)
        symbol = name
        for suffix in itertools.count(1):
            if symbol not in self.taken:
                break
            symbol = f"{name}_{suffix}"
        self.taken.add(symbol)
        return Variable(symbol, dtype, next(self.counter))


def unsupported(node: ast.AST) -> str:
    """The first construct in `node`, in source order, that the corpus has no operator or type for, or ''.

    The constructs are the functions of `UNSUPPORTED` by name, bit operators and float literals. `min_value` is also an
    attribute of a bound, and counts only when evaluated.
    """
    name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
    if name in UNSUPPORTED and name != "min_value":
        return UNSUPPORTED[name]
    if isinstance(node, ast.BinOp) and isinstance(node.op, BIT_OPERATORS):
        return BIT
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return FLOAT
    for child in ast.iter_child_nodes(node):
        if reason := unsupported(child):
            return reason
    return ""


def context_facts(context: Context) -> Facts | Poison:
    """The facts of a context's constraints, or the reason why the corpus cannot state one."""
    facts: list[Relation] = []
    for constraint in context.constraints:
        if isinstance(constraint, Poison):
            return constraint
        facts += constraint.facts
    return tuple(facts)


def analyzer_facts(analyzer: Analyzer | Facts | Poison) -> Facts:
    """The facts an analyzer holds; a SkipError if the corpus cannot state one."""
    facts = analyzer.facts if isinstance(analyzer, Analyzer) else analyzer
    if isinstance(facts, Poison):
        raise SkipError(facts.reason, facts.detail)
    return facts


def analysis(analyzer: Analyzer, name: str, args: list[object]) -> object:
    """A method of an analyzer: a synchronization with a context, a copy, or an analysis of `args`."""
    if name == "sync_constraint_context":
        context = args[0]
        if not isinstance(context, Context):
            raise PortError(f"sync with {context}")
        analyzer.facts = context_facts(context)
        return None
    if name == "clone":
        return Analyzer(analyzer.facts)
    if name in ("simplify", "rewrite_simplify", "canonical_simplify"):
        return Simplified(args[0], analyzer.facts)
    if name == "const_int_bound":
        return Bound(index(args[0]), analyzer_facts(analyzer))
    if name == "can_prove":
        return Provable(boolean(args[0]), analyzer_facts(analyzer))
    if name == "can_prove_equal":
        return Provable(Relation("==", index(args[0]), index(args[1])), analyzer_facts(analyzer))
    if args:
        index(args[0])
    raise SkipError(OTHER, f"Analyzer.{name}")


def typed(dtype: str, value: object) -> object:
    """A literal of the TVM type `dtype`."""
    if dtype == "bool":
        return Truth(bool(value))
    if dtype not in INDEX_TYPES:
        raise SkipError(dtype_reason(dtype), dtype)
    return Tvm(index(value))


def returned(node: ast.FunctionDef) -> ast.expr | None:
    """The expression of a function whose body is one `return`, after an optional docstring; None otherwise."""
    body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    if len(body) == 1 and isinstance(body[0], ast.Return):
        return body[0].value
    return None


class Evaluator:
    """Evaluates the expressions of a test on a model of the `tvm_tirx` constructors."""

    def __init__(self, scope: dict[str, object], names: Names) -> None:
        self.scope = scope
        self.names = names

    def value(self, node: ast.expr) -> object:  # noqa: C901, PLR0911, PLR0912  # one case per expression kind
        """The value of `node`; a SkipError when the corpus cannot state it."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                raise SkipError(FLOAT)
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.scope:
                raise PortError(f"line {node.lineno}: unknown name {node.id}")
            found = self.scope[node.id]
            if isinstance(found, Poison):
                raise SkipError(found.reason, found.detail)
            return found
        if isinstance(node, ast.Attribute):
            return self.attribute(self.value(node.value), node.attr)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.binary(node)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.value(node.operand)
            if isinstance(operand, int) and not isinstance(operand, bool):
                return -operand
            return Tvm(operation("*", index(operand), -1))
        if isinstance(node, ast.Compare):
            return self.compare(node)
        if isinstance(node, ast.Tuple | ast.List):
            return tuple(self.value(element) for element in node.elts)
        if isinstance(node, ast.Dict):
            keys = [key for key in node.keys if key is not None]
            if len(keys) != len(node.keys):
                raise SkipError(OTHER, "dict unpacking")
            return {self.value(key): self.value(value) for key, value in zip(keys, node.values, strict=True)}
        if isinstance(node, ast.Subscript):
            container, key = self.value(node.value), self.value(node.slice)
            if isinstance(container, tuple) and isinstance(key, int):
                return container[key]
            if isinstance(container, dict):
                return container[key]
            raise SkipError(OTHER, ast.unparse(node))
        if isinstance(node, ast.ListComp | ast.DictComp | ast.GeneratorExp | ast.SetComp):
            raise SkipError(COMPREHENSION)
        raise SkipError(OTHER, ast.unparse(node))

    def compare(self, node: ast.Compare) -> object:
        """A comparison as the operator builds it; of two literals, a literal, as Python and `TryConstFold` give."""
        if len(node.ops) != 1 or type(node.ops[0]) not in COMPARISONS:
            raise SkipError(OTHER, ast.unparse(node))
        return relation(COMPARISONS[type(node.ops[0])], self.value(node.left), self.value(node.comparators[0]))

    def binary(self, node: ast.BinOp) -> object:
        """A Python operator: on two Python integers, Python's; otherwise the TVM operation it builds."""
        if isinstance(node.op, BIT_OPERATORS):
            raise SkipError(BIT)
        a, b = self.value(node.left), self.value(node.right)
        python = all(isinstance(v, int) and not isinstance(v, bool) for v in (a, b))
        if isinstance(node.op, ast.Pow) and isinstance(a, int) and isinstance(b, int):
            return a**b
        if isinstance(node.op, ast.Div):
            index(a)
            index(b)
            raise SkipError(FLOAT if python else OTHER, "/")
        if type(node.op) not in OPERATORS:
            raise SkipError(OTHER, ast.unparse(node))
        result = operation(OPERATORS[type(node.op)], index(a), index(b))
        return result if python else Tvm(result)

    def attribute(self, owner: object, attr: str) -> object:
        """`owner.attr`."""
        if isinstance(owner, Dotted):
            if owner.name == "ConstIntBound" and attr in ("NEG_INF", "POS_INF"):
                return NEG_INF if attr == "NEG_INF" else POS_INF
            return Dotted(f"{owner.path}.{attr}")
        if isinstance(owner, Interval):
            raise SkipError(INTERVAL_OBJECT, attr)
        if isinstance(owner, KnownBound) and attr in ("min_value", "max_value"):
            return getattr(owner, attr)
        if isinstance(owner, Checker) and attr in ("analyzer", "constraints"):
            return getattr(owner, attr)
        if isinstance(owner, Analyzer | Context | Checker | Variable | Tvm | Relation):
            return Method(owner, attr)
        raise SkipError(OTHER, f"{type(owner).__name__}.{attr}")

    def arguments(self, node: ast.Call) -> tuple[list[object], dict[str, object]]:
        """The values of a call's arguments."""
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                self.value(arg.value)
                raise SkipError(OTHER, "starred argument")
        args = [self.value(arg) for arg in node.args]
        return args, {str(keyword.arg): self.value(keyword.value) for keyword in node.keywords}

    def call(self, node: ast.Call) -> object:
        """A call of a `tvm_tirx` function, a method or a helper of the test file."""
        func = self.value(node.func)
        if isinstance(func, Dotted) and func.name in UNSUPPORTED:
            raise SkipError(UNSUPPORTED[func.name])
        if isinstance(func, Method) and func.name == "append" and isinstance(func.owner, Context):
            func.owner.constraints.append(self.constraint(node))
            return None
        args, kwargs = self.arguments(node)
        if isinstance(func, Dotted):
            return self.function(func, args, kwargs)
        if isinstance(func, Method):
            return self.method(func, args)
        if isinstance(func, Helper):
            return self.helper(func, args)
        raise SkipError(OTHER, ast.unparse(node.func))

    def helper(self, func: Helper, args: list[object]) -> object:
        """A checker class of the test file, or a helper function whose body is one `return`."""
        if func.name in CHECKERS:
            return Checker(CHECKERS[func.name])
        body = returned(func.node) if isinstance(func.node, ast.FunctionDef) else None
        if isinstance(func.node, ast.FunctionDef) and body is not None:
            parameters = [arg.arg for arg in func.node.args.args]
            if len(parameters) != len(args):
                raise PortError(f"{func.name} of {len(args)} arguments")
            return Evaluator({**self.scope, **dict(zip(parameters, args, strict=True))}, self.names).value(body)
        raise SkipError(OTHER, func.name)

    def constraint(self, node: ast.Call) -> Constraint | Poison:
        """The argument of `context.append`, or the reason why the corpus cannot state it."""
        try:
            (value,), _kwargs = self.arguments(node)
        except SkipError as error:
            return Poison(error.reason, error.detail)
        if not isinstance(value, Constraint):
            raise PortError(f"line {node.lineno}: append of {value}")
        return value

    def function(self, func: Dotted, args: list[object], kwargs: dict[str, object]) -> object:  # noqa: C901, PLR0911, PLR0912  # one case per function
        """A `tvm_tirx` function or class."""
        name = func.name
        if func.path.startswith("tvm_tirx.script.tirx."):
            return typed(name, args[0])
        if name == "Var":
            return self.names.variable(*args, *kwargs.values())
        if name == "const":
            return typed(str(args[1]) if len(args) > 1 else str(kwargs.get("dtype", "int32")), args[0])
        if name == "IntImm":
            dtype, value = (args[0], args[1]) if args else (kwargs["ty"], kwargs["value"])
            return typed(str(dtype), value)
        if name in ("min", "max") and args[0] is args[1]:
            return args[0]  # `TryConstFold` returns `a` when `a.same_as(b)`
        if name in FOLDING or name in NODES:
            folding = name in FOLDING
            return Tvm(operation((FOLDING if folding else NODES)[name], index(args[0]), index(args[1]), fold=folding))
        if name in RELATIONS:
            return relation(RELATIONS[name], args[0], args[1], fold=False)
        if name == "all":
            return conjunction([boolean(arg) for arg in args])
        if name in ("And", "Or"):
            return Logic(name.lower(), tuple(boolean(arg) for arg in args))
        if name == "Not":
            return Logic("not", (boolean(args[0]),))
        if name in ("Analyzer", "ConstraintContext"):
            return Analyzer() if name == "Analyzer" else Context()
        if name == "ConstIntBound":
            low, high = args
            if not isinstance(low, int) or not isinstance(high, int):
                raise PortError(f"ConstIntBound({low}, {high})")
            return KnownBound(low, high)
        if name == "PredicateConstraint":
            return Constraint(tuple(conjuncts(boolean(args[0]))))
        if name == "BindingConstraint":
            return Constraint((Relation("==", index(args[0]), index(args[1])),))
        if name == "RangeConstraint":
            interval = args[1]
            if not isinstance(interval, Interval):
                raise PortError(f"RangeConstraint over {interval}")
            return Constraint(tuple(domain_facts(str(index(args[0])), interval)))
        if name in ("Range", "from_min_extent"):
            return self.range(name, args, kwargs)
        if name == "IntervalSet":
            low, high = [*args, kwargs.get("min_value"), kwargs.get("max_value")][:2]
            return Interval(index(low), index(high))
        raise SkipError(OTHER, func.path)

    @staticmethod
    def range(name: str, args: list[object], kwargs: dict[str, object]) -> Interval:
        """`Range(begin, end)`, `Range(end)` or `Range.from_min_extent(min, extent)` as a closed interval."""
        values = [*args, *(kwargs[key] for key in ("begin", "end") if key in kwargs)]
        if name == "from_min_extent":
            low, extent = index(values[0]), index(values[1])
            return Interval(low, operation("-", operation("+", low, extent), 1))
        low, end = (0, index(values[0])) if len(values) == 1 else (index(values[0]), index(values[1]))
        return Interval(low, operation("-", end, 1))

    @staticmethod
    def method(func: Method, args: list[object]) -> object:
        """A method of a variable, an expression, an analyzer or a context."""
        owner, name = func.owner, func.name
        if isinstance(owner, Variable | Tvm) and name == "astype":
            raise SkipError(VECTOR if dtype_reason(str(args[0])) == VECTOR else CAST, str(args[0]))
        if isinstance(owner, Variable | Tvm) and name == "equal":
            return relation("==", owner, args[0])
        if isinstance(owner, Context) and name == "snapshot":
            return Context(list(owner.constraints))
        if isinstance(owner, Analyzer):
            return analysis(owner, name, args)
        raise SkipError(OTHER, f"{type(owner).__name__}.{name}")


def imports(statement: ast.Import | ast.ImportFrom, scope: dict[str, object]) -> None:
    """Binds the names of an import to their dotted paths."""
    for alias in statement.names:
        if isinstance(statement, ast.Import):
            scope[alias.asname or alias.name.split(".")[0]] = Dotted(
                alias.name if alias.asname else alias.name.split(".")[0]
            )
        else:
            scope[alias.asname or alias.name] = Dotted(f"{statement.module}.{alias.name}")


def assign(targets: Sequence[ast.expr], value: object, scope: dict[str, object]) -> None:
    """Binds the targets of an assignment, unpacking tuples."""
    for target in targets:
        if isinstance(target, ast.Name):
            scope[target.id] = value
        elif isinstance(target, ast.Tuple):
            values = tuple(value) if isinstance(value, tuple | dict) else (value,) * len(target.elts)
            if len(values) != len(target.elts):
                raise PortError(f"line {target.lineno}: unpacking {len(values)} values")
            for element, part in zip(target.elts, values, strict=True):
                assign([element], part, scope)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            if not isinstance(scope.get(target.value.id), Poison):
                raise PortError(f"line {target.lineno}: assignment to {ast.unparse(target)}")
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            owner = scope.get(target.value.id)
            if not isinstance(owner, Checker) or target.attr not in ("analyzer", "constraints"):
                raise PortError(f"line {target.lineno}: assignment to {ast.unparse(target)}")
            setattr(owner, target.attr, value)
        else:
            raise PortError(f"line {target.lineno}: assignment to {ast.unparse(target)}")


def evaluated(evaluator: Evaluator, node: ast.expr) -> object:
    """The value of `node`, or a Poison with the reason why the corpus cannot state it."""
    try:
        return evaluator.value(node)
    except SkipError as error:
        return Poison(error.reason, error.detail)


def contains_test_case(node: ast.AST) -> bool:
    """Whether `node` builds a `TestCase`."""
    return any(
        isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "TestCase"
        for child in ast.walk(node)
    )


def case_calls(node: ast.AST, generator: ast.FunctionDef | None = None) -> Iterator[tuple[ast.Call, ast.AST | None]]:
    """Each `TestCase(...)` call in `node` in source order, with the generator function around it, if any."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TestCase":
        yield node, generator
        return
    if isinstance(node, ast.FunctionDef):
        for decorator in node.decorator_list:
            yield from case_calls(decorator, generator)
        for statement in node.body:
            yield from case_calls(statement, node)
        return
    for child in ast.iter_child_nodes(node):
        yield from case_calls(child, generator)


def call_name(call: ast.Call) -> str:
    """The last name of the function a call calls: `verify` for `ck.verify(...)`."""
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def is_claim(statement: ast.stmt) -> bool:
    """Whether `statement` is a claim of a test: an `assert`, or a call of a checker or an assertion helper."""
    if isinstance(statement, ast.Assert):
        return True
    names = ("verify", "check_region_bound", "assert_structural_equal")
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and call_name(statement.value) in names
    )


def claims_in(statements: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """The claims in `statements` and the blocks nested in them, in source order."""
    for statement in statements:
        if is_claim(statement):
            yield statement
            continue
        handlers = statement.handlers if isinstance(statement, ast.Try) else []
        for nested in (getattr(statement, "body", []), *(h.body for h in handlers), getattr(statement, "orelse", [])):
            yield from claims_in([s for s in nested if isinstance(s, ast.stmt)])
        yield from claims_in(getattr(statement, "finalbody", []))


@dataclasses.dataclass
class File:
    """One upstream test file: its path, its module scope and the signature of its `TestCase` class."""

    path: str
    scope: dict[str, object]
    parameters: list[tuple[str, ast.expr | None]]
    cases: list[Case] = dataclasses.field(default_factory=list)

    def skip(self, line: int, test: str, error: SkipError, node: ast.AST | None = None) -> None:
        """Adds a skipped case; when `error` names no construct, a construct in `node` that the corpus lacks does."""
        reason = error.reason
        if reason in UNSPECIFIC and node is not None:
            reason = unsupported(node) or reason
        self.cases.append(
            Case(self.path, line, test, skipped=reason, detail=error.detail if reason == error.reason else "")
        )

    def stated(self, line: int, test: str, build: Callable[[], list[Query]], node: ast.AST | None = None) -> None:
        """Adds the case whose queries `build()` returns, or a skipped case when it raises a SkipError."""
        try:
            self.cases.append(Case(self.path, line, test, tuple(build())))
        except SkipError as error:
            self.skip(line, test, error, node)

    def bind(self, call: ast.Call) -> dict[str, ast.expr | None]:
        """The arguments of a `TestCase` call by parameter name, with their defaults."""
        bound = dict(self.parameters)
        bound.update(zip(bound, call.args, strict=False))
        bound.update((str(keyword.arg), keyword.value) for keyword in call.keywords)
        return bound


def rewrite_case(evaluator: Evaluator, arguments: dict[str, ast.expr | None]) -> list[Query]:
    """The queries of `TestCase(before, expected, preconditions)` of test_rewrite_simplify.py."""
    before_node, expected_node, preconditions = arguments["before"], arguments["expected"], arguments["preconditions"]
    if before_node is None or expected_node is None:
        raise PortError("a TestCase without before or expected")
    before = evaluator.value(before_node)
    expected = evaluator.value(expected_node)
    given: Facts = ()
    if preconditions is not None:
        condition = evaluator.value(preconditions)
        parts = condition if isinstance(condition, tuple) else (condition,)
        given = tuple(rel for part in parts for rel in conjuncts(boolean(part)))
    return claimed(before, expected, given)


def bound_case(evaluator: Evaluator, arguments: dict[str, ast.expr | None]) -> list[Query]:
    """The query of `TestCase(expr, expected_bounds, known_bounds, constraint)` of test_const_int_bound.py."""
    expr_node, bounds_node = arguments["expr"], arguments["expected_bounds"]
    if expr_node is None or bounds_node is None:
        raise PortError("a TestCase without expr or expected_bounds")
    expr = index(evaluator.value(expr_node))
    bounds = evaluator.value(bounds_node)
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise PortError(f"expected bounds {bounds}")
    low, high = bounds
    facts: list[Relation] = []
    if arguments["known_bounds"] is not None:
        known = evaluator.value(arguments["known_bounds"])
        if not isinstance(known, dict):
            raise PortError(f"known bounds {known}")
        for variable, (lo, hi) in known.items():
            symbol = index(variable)
            facts += [Relation(">=", symbol, index(lo))] if lo != NEG_INF else []
            facts += [Relation("<=", symbol, index(hi))] if hi != POS_INF else []
    if arguments["constraint"] is not None:
        facts += conjuncts(boolean(evaluator.value(arguments["constraint"])))
    return [bound_query(expr, tuple(facts), low, high)]


def class_cases(
    file: File, node: ast.ClassDef, read: Callable[[Evaluator, dict[str, ast.expr | None]], list[Query]]
) -> None:
    """Adds the cases of a test class: each of its `TestCase` calls."""
    scope = dict(file.scope)
    evaluator = Evaluator(scope, Names())
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets, value = [statement.target], statement.value
        else:
            continue
        if not contains_test_case(value):
            assign(targets, evaluated(evaluator, value), scope)
    xfail = any("xfail" in ast.unparse(decorator) for decorator in node.decorator_list)
    for call, generator in case_calls(node):
        if xfail:
            file.skip(call.lineno, node.name, SkipError(EXPECTED_FAILURE))
        elif generator is not None:
            file.skip(call.lineno, node.name, SkipError(unsupported(call) or unsupported(generator) or GENERATED))
        else:
            file.stated(call.lineno, node.name, lambda call=call: read(evaluator, file.bind(call)), call)


def int_set(data: Expr, low: Expr, high: Expr, given: Facts) -> list[Query]:
    """`range data` for literal ends; `prove low <= data` and `prove data <= high` otherwise."""
    if isinstance(low, int) and isinstance(high, int):
        return [bound_query(data, given, low, high)]
    sides = [(low, data), (data, high)]
    queries = [
        Query("prove", relation_text(Relation("<=", a, b)), texts(given), "True")
        for a, b in sides
        if text(a) != text(b)
    ]
    if not queries:
        raise SkipError(BOUND_IS_EXPRESSION)
    return queries


class FunctionReader:
    """Reads the statements of a test function and adds its claims to the file's cases."""

    def __init__(self, file: File, node: ast.FunctionDef) -> None:
        self.file = file
        self.node = node
        self.test = node.name
        self.scope = dict(file.scope)
        for arg in node.args.args:
            self.scope[arg.arg] = Poison(PARAMETRIZED)
        self.evaluator = Evaluator(self.scope, Names())
        self.modular: dict[str, Modular] = {}

    def read(self) -> None:
        """Add a case for each claim in the function, or one skipped case if it contains no claims."""
        found = len(self.file.cases)
        self.block(self.node.body)
        if self.modular:
            raise PortError(f"{self.test}: modular sets {sorted(self.modular)} without coeff and base")
        if len(self.file.cases) == found:
            self.file.skip(self.node.lineno, self.test, SkipError(OTHER, "no claim"))

    def block(self, statements: list[ast.stmt]) -> None:  # noqa: C901  # one case per statement kind
        """Runs `statements` in order."""
        for statement in statements:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
                continue  # a docstring
            if isinstance(statement, ast.Try):
                if statement.handlers or statement.orelse:
                    raise PortError(f"{self.file.path}:{statement.lineno}: a try with except or else")
                self.block(statement.body)
                self.block(statement.finalbody)
            elif isinstance(statement, ast.With):
                self.with_block(statement)
            elif isinstance(statement, ast.If):
                self.branch(statement)
            elif isinstance(statement, ast.For):
                self.unrun(statement.body, SkipError(LOOP), statement)
            elif isinstance(statement, ast.FunctionDef):
                self.unrun(statement.body, SkipError(OTHER, "nested function"), statement, local=True)
                self.scope[statement.name] = Poison(OTHER, "nested function")
            elif isinstance(statement, ast.Assign):
                self.assignment(statement)
            elif isinstance(statement, ast.Assert):
                self.assertion(statement)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                self.expression(statement.value)
            elif not isinstance(statement, ast.Delete | ast.Pass):
                raise PortError(f"{self.file.path}:{statement.lineno}: statement {ast.unparse(statement)[:40]}")

    def with_block(self, statement: ast.With) -> None:
        """A `with` block: its body runs, unless it expects an exception (`pytest.raises`)."""
        if any("raises" in ast.unparse(item.context_expr) for item in statement.items):
            self.unrun(statement.body, SkipError(OTHER, "pytest.raises"), statement)
        else:
            self.block(statement.body)

    def branch(self, statement: ast.If) -> None:
        """An `if`: the branch its condition selects runs; when the condition is not a Python value, neither does."""
        try:
            condition = self.evaluator.value(statement.test)
        except SkipError:
            condition = None
        if isinstance(condition, Truth | bool):
            chosen = condition.value if isinstance(condition, Truth) else condition
            self.block(statement.body if chosen else statement.orelse)
            return
        error = SkipError(OTHER, f"if {ast.unparse(statement.test)[:40]}")
        self.unrun([*statement.body, *statement.orelse], error, statement)

    def unrun(self, statements: list[ast.stmt], error: SkipError, node: ast.AST, *, local: bool = False) -> None:
        """Statements that do not run: each claim in them is a skipped case.

        Unless the statements are the body of a nested function (`local`), each name they assign becomes a Poison, and
        each context they append to and each analyzer they synchronize holds unknown facts from then on.
        """
        for claim in claims_in(statements):
            self.file.skip(claim.lineno, self.test, error, node)
        if not local:
            self.forget(statements, Poison(error.reason, error.detail))

    def forget(self, statements: list[ast.stmt], poison: Poison) -> None:
        """The effects of statements that do not run: what they assign, append to or synchronize becomes `poison`."""
        effects = ("append", "sync_constraint_context")
        for child in ast.walk(ast.Module(body=statements, type_ignores=[])):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in effects:
                owner = evaluated(self.evaluator, child.func.value)
                if isinstance(owner, Context) and child.func.attr == "append":
                    owner.constraints.append(poison)
                if isinstance(owner, Analyzer) and child.func.attr == "sync_constraint_context":
                    owner.facts = poison
            names = [name for target in getattr(child, "targets", []) for name in ast.walk(target)]
            self.scope.update((name.id, poison) for name in names if isinstance(name, ast.Name))

    def assignment(self, statement: ast.Assign) -> None:
        """`name = value`: a `modular_set` call starts a claim."""
        value = statement.value
        func = value.func if isinstance(value, ast.Call) else None
        if not isinstance(func, ast.Attribute) or func.attr != "modular_set":
            assign(statement.targets, evaluated(self.evaluator, value), self.scope)
            return
        (target,) = statement.targets
        if not isinstance(target, ast.Name) or not isinstance(value, ast.Call):
            raise PortError(f"{self.file.path}:{statement.lineno}: modular_set assigned to {ast.unparse(target)}")
        if target.id in self.modular:
            raise PortError(f"{self.test}: modular set {target.id} without coeff and base")
        try:
            analyzer = self.evaluator.value(func.value)
            if not isinstance(analyzer, Analyzer):
                raise PortError(f"modular_set of {analyzer}")
            pending = Modular(index(self.evaluator.value(value.args[0])), analyzer_facts(analyzer), statement.lineno)
            self.modular[target.id] = pending
            self.scope[target.id] = pending
        except SkipError as error:
            self.scope[target.id] = Poison(error.reason, error.detail)
            self.file.skip(statement.lineno, self.test, error, value)

    def assertion(self, statement: ast.Assert) -> None:
        """An `assert`: a part of a modular set, a `const_int_bound`, a provable claim or another claim."""
        test = statement.test
        if isinstance(test, ast.Compare) and isinstance(test.left, ast.Attribute):
            attr, owner = test.left.attr, test.left.value
            if attr in ("coeff", "base") and isinstance(owner, ast.Name):
                self.modular_part(owner.id, attr, test.comparators[0], statement.lineno)
                return
        self.file.stated(statement.lineno, self.test, lambda: self.claim(test), statement)

    def modular_part(self, name: str, attr: str, value: ast.expr, line: int) -> None:
        """`assert m.coeff == c` or `assert m.base == b`; the claim is complete when both are known."""
        if isinstance(self.scope.get(name), Poison):
            return
        if name not in self.modular:
            raise PortError(f"{self.file.path}:{line}: {name}.{attr} of no modular set")
        pending = self.modular[name]
        number = self.evaluator.value(value)
        if not isinstance(number, int) or isinstance(number, bool):
            raise PortError(f"{self.file.path}:{line}: {name}.{attr} == {number}")
        setattr(pending, attr, number)
        if pending.coeff is None or pending.base is None:
            return
        del self.modular[name]
        coeff, base, expr = pending.coeff, pending.base, pending.expr

        def queries() -> list[Query]:
            if isinstance(expr, int):
                raise SkipError(LITERAL)
            if coeff == 1:
                raise SkipError(NO_CONGRUENCE)
            claim = f"{text(expr)} == {base}" if coeff == 0 else f"mod({text(expr)}, {coeff}) == {base}"
            return [Query("prove", claim, texts(pending.facts), "True")]

        self.file.stated(pending.line, self.test, queries)

    def claim(self, test: ast.expr) -> list[Query]:
        """The queries of an asserted `const_int_bound` end or pair of ends, or of `can_prove`."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            self.evaluator.value(test.operand)
            raise SkipError(NOT_PROVABLE)
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
            return self.bound_claim(test)
        value = self.evaluator.value(test)
        if isinstance(value, Provable):
            return always(value.claim, value.facts)
        raise SkipError(OTHER, ast.unparse(test)[:40])

    def bound_claim(self, test: ast.Compare) -> list[Query]:
        """`assert b.min_value == lo`, `assert b.max_value == hi` or `assert (b.min_value, b.max_value) == (lo, hi)`."""
        left, right = test.left, test.comparators[0]
        ends = left.elts if isinstance(left, ast.Tuple) else [left]
        values = self.evaluator.value(right)
        values = values if isinstance(values, tuple) else (values,)
        bounds: dict[str, tuple[Bound, object]] = {}
        for end, value in zip(ends, values, strict=True):
            if not isinstance(end, ast.Attribute) or end.attr not in ("min_value", "max_value"):
                self.evaluator.value(end)
                raise SkipError(OTHER, ast.unparse(test)[:40])
            bound = self.evaluator.value(end.value)
            if not isinstance(bound, Bound):
                raise SkipError(OTHER, ast.unparse(end))
            bounds[end.attr] = (bound, value)
        if len({bound for bound, _value in bounds.values()}) != 1:
            raise PortError(f"{self.file.path}:{test.lineno}: the ends of two bounds in one assertion")
        (bound, _value), *_others = bounds.values()
        low = bounds["min_value"][1] if "min_value" in bounds else None
        high = bounds["max_value"][1] if "max_value" in bounds else None
        return [bound_query(bound.expr, bound.facts, low, high)]

    def expression(self, call: ast.Call) -> None:
        """A call statement: a check of a checker or an assertion helper is a claim; any other call runs."""
        name = call_name(call)
        if name == "verify":
            self.file.stated(call.lineno, self.test, lambda: self.verify(call), call)
        elif name in ("check_region_bound", "assert_structural_equal"):
            self.file.stated(call.lineno, self.test, lambda: self.structural(call), call)
        elif name not in IGNORED_HELPERS:
            self.effect(call)

    def effect(self, call: ast.Call) -> None:
        """A call for its effect: a constraint or a synchronization. A call on another value has no effect on facts."""
        func = call.func
        owner = evaluated(self.evaluator, func.value) if isinstance(func, ast.Attribute) else None
        if isinstance(owner, Analyzer) and call_name(call) in IGNORED_METHODS:
            return
        try:
            self.evaluator.value(call)
        except SkipError as error:
            if isinstance(owner, Analyzer) and call_name(call) == "sync_constraint_context":
                owner.facts = Poison(error.reason, error.detail)
            elif isinstance(owner, Analyzer | Context | Checker):
                message = f"{self.file.path}:{call.lineno}: {ast.unparse(call)[:60]}: {error.reason} {error.detail}"
                raise PortError(message) from error

    def structural(self, call: ast.Call) -> list[Query]:
        """`assert_structural_equal(analyzer.simplify(e), expected)`: a simplification; another such call skips."""
        value = self.evaluator.value(call.args[0]) if call_name(call) == "assert_structural_equal" else None
        if isinstance(value, Simplified):
            return claimed(value.value, self.evaluator.value(call.args[1]), analyzer_facts(value.facts))
        self.evaluator.value(call)
        raise SkipError(OTHER, call_name(call))

    def verify(self, call: ast.Call) -> list[Query]:
        """`ck.verify(data, expected)` of a canonical checker or `ck.verify(data, dmap, expected)` of an int-set one."""
        if not isinstance(call.func, ast.Attribute):
            raise PortError(f"{self.file.path}:{call.lineno}: verify of no checker")
        checker = self.evaluator.value(call.func.value)
        if not isinstance(checker, Checker):
            raise PortError(f"verify of {checker}")
        given = analyzer_facts(checker.analyzer)
        args, _kwargs = self.evaluator.arguments(call)
        if checker.kind == "canonical":
            data, expected = args
            return claimed(data, expected, given)
        data, domains, expected = args
        if not isinstance(domains, dict) or not isinstance(expected, tuple) or len(expected) != 2:
            raise PortError(f"{self.file.path}:{call.lineno}: verify of a domain map {domains} and a bound {expected}")
        names = [index(variable) for variable in domains]
        relaxed = {name for name in names if isinstance(name, str)}
        facts = [fact for fact in given if not (symbols(fact.lhs) | symbols(fact.rhs)) & relaxed]
        for name, interval in zip(names, domains.values(), strict=True):
            if not isinstance(interval, Interval) or not isinstance(name, str):
                raise PortError(f"{self.file.path}:{call.lineno}: a domain {interval} of {name}")
            facts += domain_facts(name, interval)
        return int_set(index(data), index(expected[0]), index(expected[1]), tuple(facts))


def init_parameters(node: ast.ClassDef) -> list[tuple[str, ast.expr | None]]:
    """The parameters of `TestCase.__init__` after `self`, with their defaults."""
    for statement in node.body:
        if isinstance(statement, ast.FunctionDef) and statement.name == "__init__":
            args = [arg.arg for arg in statement.args.args[1:]]
            defaults: list[ast.expr | None] = [None] * (len(args) - len(statement.args.defaults))
            defaults += [
                None if isinstance(d, ast.Constant) and d.value is None else d for d in statement.args.defaults
            ]
            return list(zip(args, defaults, strict=True))
    raise PortError("TestCase without __init__")


def read_file(checkout: pathlib.Path, path: str) -> list[Case]:
    """The cases of one upstream test file, in file order."""
    module = ast.parse((checkout / path).read_text(), path)
    file = File(path, {name: Poison(OTHER, name) for name in BUILTINS}, [])
    for statement in module.body:
        if isinstance(statement, ast.Import | ast.ImportFrom):
            imports(statement, file.scope)
        elif isinstance(statement, ast.Assign):
            assign(statement.targets, evaluated(Evaluator(file.scope, Names()), statement.value), file.scope)
        elif isinstance(statement, ast.ClassDef):
            bases = [ast.unparse(base) for base in statement.bases]
            if "BaseCompare" in bases:
                class_cases(file, statement, rewrite_case if path == REWRITE else bound_case)
            elif statement.name == "TestCase":
                file.parameters = init_parameters(statement)
            else:
                file.scope[statement.name] = Helper(statement.name, statement)
        elif isinstance(statement, ast.FunctionDef):
            if statement.name.startswith("test_"):
                FunctionReader(file, statement).read()
            else:
                file.scope[statement.name] = Helper(statement.name, statement)
    return file.cases


def cases(checkout: pathlib.Path) -> list[Case]:
    """The cases of TVM's arithmetic-analyzer tests in `checkout`, in file order."""
    return [case for path in TEST_FILES for case in read_file(checkout, path)]


PORT = Port(name="tvm-tests", provenance=PROVENANCE, cases=cases)
