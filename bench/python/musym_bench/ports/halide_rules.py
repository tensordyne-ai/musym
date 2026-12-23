# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates the rewrite rules of Halide's simplifier into the corpus `halide-rules` and Halide's answers.

See bench/CORPORA.md, halide-rules and halide-rule-instances.

The translator reads the `src/Simplify_*.cpp` files of Halide that hold rules, as text.
A case is one call `rewrite(lhs, rhs)` or `rewrite(lhs, rhs, predicate)`: where the predicate holds, Halide replaces
`lhs` with `rhs`. Its queries state the rule as a parametric theorem of the integers over symbolic constants, as the
rule verifier of apps/simplifier_rule_verifier proves it. The simplifier applies a rule to literal constants only,
which the corpus `halide-rule-instances` (module `halide_rule_instances`) covers. The queries:
- Two integer expressions: `prove lhs == rhs` with `True`, under the facts.
- Two formulas: their equivalence, as the module `halide` states one. A relation and `true` or `false` is `prove lhs`
  with `True` or `False`; a conjunction and `false` is `prove` of its last relation under the others with `False`; a
  disjunction and `true` is `prove` of its last relation where the others fail. Two conjunctions of relations, or two
  disjunctions, are one `prove` with `True` per relation of each side, under the facts and the relations of the other
  side.
The wildcards `x`, `y`, `z`, `w`, `u`, `v` and the constant wildcards `c0` to `c5` are symbols: an integer constant
is any integer, so a rule of constants claims as much as one of symbols. `a` and `b` in `rhs` are the two operands of
`lhs`. A test is the `visit` function of an IR node, such as `visit(Add)`.

Which rules apply to which type, from the conditions around each call (`&&` before it in the same expression, and
`if` around its block) and its predicate:
- They apply to a signed integer of 32 bits or more: `no_overflow`, `no_overflow_int` and `no_overflow_scalar_int`
  of the type, and `!t.is_float()`, `!t.is_uint()` and `t.is_int()` of it (src/Simplify_Internal.h), hold for it;
  `t.is_float()`, `t.is_bool()` and `!no_overflow(t)` do not. A rule under a condition that does not hold is skipped
  (`other type`), and so is one whose predicate tests `is_float(x)`.
- `has_facts()` says whether facts are known; it does not change what the rule claims and is left out. A `switch`,
  `for` or other block around a rule adds no condition.
- `denominator_non_zero` (src/Simplify_Div.cpp) says that the divisor, the right operand of `lhs`, is not zero: a fact
  `divisor != 0`.

The predicate's conjuncts are facts. A predicate that is a disjunction of conjunctions gives the queries of each
conjunction, so that each holds under its own facts. Its helpers (src/IRMatch.h):
- `fold(e)` is `e`: the simplifier computes it at the rule's type, which for unbounded integers is `e` itself.
- `can_prove(e, this)` is `e`. `in_range(v, lo, hi, this)` is `lo <= v` and `v < hi` (apps/simplifier_rule_verifier/
  README.md). `linear_min_diff(a, ca, b, cb, this) >= k` is `a*ca - b*cb >= k`, a lower bound of the facts, and
  `linear_max_diff(...) <= k` and `min_diff`, `max_diff` likewise.
- `!overflows(e)` holds for unbounded integers and is left out. `is_const(x)` and `!is_const(x)` are left out: they
  say how `x` is written, which does not change the integers it can take. `is_const(x, k)` is `x == k`.
The README of apps/simplifier_rule_verifier states the semantics the rules are verified under: signed integers of 32
bits or more are unbounded, `/` and `%` are Euclidean and zero for a zero divisor. The module `halide` maps them,
and splits a rule on the sign of each divisor whose sign neither a literal nor the facts give, such as `c0`. No query
states a zero divisor: there some rules do not hold, and the simplifier never applies them, since it folds a division
by the literal zero to 0 first. `fold(c0 < c1)` in `rhs` is the relation.

Skipped cases, by reason, besides those of the module `halide` (`vector`, `select`, `boolean`, `cast`, `call`,
`type limit`, `divisor sign`, `zero divisor`):
- `other type`: the rule applies to floats, booleans or integers that wrap only.
- `overflow`: a pattern of `IRMatcher::Overflow()`, or a predicate that needs an overflow.
- `context value`: the rule reads what the simplifier knows of an operand, such as its alignment (`a_mod`, `a_rem`).
- `predicate`: a predicate helper the translator cannot state, or a comparison of a diff bound in the wrong direction.
- `never applies`: the predicate is false for every value, such as `false` itself.
- `same text`: both sides print the same, such as `fold(c0 + c1)` for `c0 + c1`, or `(x * y) * c0` for `x * (y * c0)`.
"""

import dataclasses
import itertools
import pathlib
from collections.abc import Callable

from musym_bench.ports import cpp, halide
from musym_bench.ports.base import UNCHANGED, Case, Expr, Op, Port, PortError, Provenance, Query
from musym_bench.ports.halide import (
    BOOLEAN,
    CALL,
    CAST,
    RELATIONS,
    SELECT,
    TYPE_LIMIT,
    VECTOR,
    Bool,
    Formula,
    Int,
    Other,
    SkipError,
    arithmetic,
    as_bool,
    as_int,
    first_other,
    negated,
    negation,
)

RULE_FILES = {
    "src/Simplify_Add.cpp": "a07b2a13161d7a2b535158aef1466d9d47610e190175d4362dee17fed4b7479d",
    "src/Simplify_And.cpp": "dc5894dd41f21e19316f6aa1e21bc37d93e262dd651e439d86fbce0426162dec",
    "src/Simplify_Div.cpp": "4bd2a5872f010c7f32e259e5482b5ad85ad349c98b3dcea707e46591c99e7a56",
    "src/Simplify_EQ.cpp": "d2ae5642cc3904d05e5bdad473eb8faf6d4f307e211f6c948cadac1380333f9a",
    "src/Simplify_Exprs.cpp": "a0687a709bace36da26e1c6edda97b426f1007164c128933b35626908b6895ba",
    "src/Simplify_LT.cpp": "2b1fe54d7bb19896ebf3eda67cc3bc5db15ce1343db25a326ab863d1f33dda3a",
    "src/Simplify_Max.cpp": "a9fd7e4d839a54a1e06971a38be98d6fab68952715baf7792850cb6bf6502a2a",
    "src/Simplify_Min.cpp": "f4c178631b484c3b45e6354d2a981932f7faa255fb61f4c1aaca56c98fe079b6",
    "src/Simplify_Mod.cpp": "de9036214132a1b4477f18620d25341c48bd8f910d61c10c0bcde60f6a185d01",
    "src/Simplify_Mul.cpp": "6b4ec3b572f69202f7b26a7f8edab922481fa575b81f6be3bcf2b72cde7c06b6",
    "src/Simplify_Not.cpp": "a36f4e943008bd9cf0be0190736dae18be8485c01663ce98e1ed2bda1473d9ef",
    "src/Simplify_Or.cpp": "595ba367d181c6d6f1cca43770a7b95ae555577fab595491786df9d5772f0b9a",
    "src/Simplify_Select.cpp": "a79b9d576383158872f85ca7b5c5117a4caf315ad00d21eb378eba4ac4663ff1",
    "src/Simplify_Sub.cpp": "742a96550f274dec4de4d7ba7d3254764ba6baa5a44b478103ef9a1715e3a784",
}
PROVENANCE = Provenance(
    project="Halide",
    repository=halide.REPOSITORY,
    commit=halide.COMMIT,
    files={**RULE_FILES, halide.LICENSE: halide.LICENSE_SHA256},
    spdx="MIT",
    copyright=halide.COPYRIGHT,
    licenses=(halide.LICENSE,),
)

OTHER_TYPE = "other type"
OVERFLOW = "overflow"
CONTEXT_VALUE = "context value"
PREDICATE = "predicate"
SAME_TEXT = "same text"
NEVER = "never applies"

WILDCARDS = {"x", "y", "z", "w", "u", "v", "c0", "c1", "c2", "c3", "c4", "c5"}
# The conditions around rules, as their tokens print joined by spaces, and whether they hold for a signed integer of
# 32 bits or more. `denominator_non_zero` is a fact instead.
CONDITIONS = {
    "no_overflow ( op -> type )": True,
    "no_overflow ( ty )": True,
    "no_overflow ( a . type ( ) )": True,
    "no_overflow_int ( op -> type )": True,
    "no_overflow_int ( ty )": True,
    "no_overflow_int ( a . type ( ) )": True,
    "no_overflow_scalar_int ( op -> type )": True,
    "! op -> type . is_float ( )": True,
    "! ty . is_float ( )": True,
    "! op -> type . is_uint ( )": True,
    "ty . is_int ( )": True,
    "has_facts ( )": True,
    "op -> type . is_float ( )": False,
    "ty . is_float ( )": False,
    "op -> type . is_bool ( )": False,
    "a . type ( ) . is_bool ( )": False,
    "! no_overflow ( op -> type )": False,
}
NONZERO_DIVISOR = "denominator_non_zero"
CONTEXT_NAMES = {"a_mod", "a_rem"}
VECTOR_NAMES = {"lanes", "arg_lanes", "factor"}
VECTOR_PATTERNS = {"broadcast", "ramp", "slice", "transpose", "h_add", "h_and", "h_or", "h_min", "h_max", "lanes_of"}


@dataclasses.dataclass(frozen=True)
class Unconstrained:
    """A predicate term that says how a matched expression is written, or that it does not overflow: always true."""


@dataclasses.dataclass(frozen=True)
class OverflowTest:
    """`overflows(e)`: false for unbounded integers, so only its negation can be left out."""


@dataclasses.dataclass(frozen=True)
class TypeTest:
    """`is_float(x)` and the like, and whether it holds for a signed integer."""

    holds: bool


@dataclasses.dataclass(frozen=True)
class DiffBound:
    """`linear_min_diff` or `linear_max_diff`: a bound, from the facts, of the difference `expr`."""

    lower: bool
    expr: Expr


def scaled(term: Expr, scale: Expr) -> Expr:
    """`term*scale`, or `term` for a scale of 1."""
    return term if scale == 1 else Op("*", (term, scale))


def conjunction(operator: str, left: object, right: object) -> object:  # noqa: PLR0911  # one case per class of term
    """`left && right` or `left || right` of predicate terms; an `Unconstrained` term drops out of a conjunction."""
    if operator == "&&":
        if isinstance(left, Unconstrained):
            return right
        if isinstance(right, Unconstrained):
            return left
        for term in (left, right):
            if isinstance(term, TypeTest):
                return Other(OTHER_TYPE) if not term.holds else (right if term is left else left)
    for term in (left, right):
        if isinstance(term, OverflowTest):
            return Other(OVERFLOW)
        if isinstance(term, Unconstrained | TypeTest):
            return Other(PREDICATE)
    a, b = as_bool(left), as_bool(right)
    if other := first_other(a, b):
        return other
    return Bool(("and" if operator == "&&" else "or", a.formula, b.formula))  # ty: ignore[missing-union-attribute]


def diff_relation(operator: str, left: object, right: object) -> object:
    """A comparison of a diff bound with a constant: `linear_min_diff(...) >= k` is `difference >= k`."""
    flipped = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
    if isinstance(right, DiffBound) and not isinstance(left, DiffBound):
        operator, left, right = flipped.get(operator, operator), right, left
    bound = as_int(right)
    if not isinstance(left, DiffBound) or isinstance(bound, Other):
        return Other(PREDICATE)
    if (left.lower and operator in (">=", ">")) or (not left.lower and operator in ("<=", "<")):
        return Bool(("rel", operator, left.expr, bound.expr))
    return Other(PREDICATE)


class PatternEvaluator:
    """The meaning of a rule's patterns and predicate: wildcards are symbols, Halide's operators act on them."""

    def __init__(self, operands: tuple[object, object] | None = None) -> None:
        self.operands = operands

    def value(self, node: halide.Node) -> object:  # noqa: PLR0911  # one case per kind of node
        """The value of `node`."""
        if node.kind == "number":
            return Int(halide.integer_literal(node.text))
        if node.kind == "name":
            return self.name(node.text)
        if node.kind == "unary":
            return self.unary(node.text, self.value(node.args[0]))
        if node.kind == "binary":
            return self.binary(node.text, self.value(node.args[0]), self.value(node.args[1]))
        if node.kind == "call":
            return self.call(node)
        if node.kind == "method":
            subject = node.args[0]
            if subject.kind == "name" and subject.text == "ty" and node.text in ("min", "max"):
                return Other(TYPE_LIMIT)
        if node.kind == "float":
            return Other(halide.FLOAT)
        raise PortError(f"line {node.line}: no pattern {node.kind} {node.text}")

    def name(self, name: str) -> object:  # one case per kind of name
        """A wildcard, an operand of the rewritten node, a literal or a value of the simplifier."""
        if name in WILDCARDS:
            return Int(name)
        if name in ("a", "b") and self.operands is not None:
            return self.operands[name == "b"]
        if name in ("true", "false"):
            return Bool(("const", name == "true"))
        if name in VECTOR_NAMES:
            return Other(VECTOR)
        if name in CONTEXT_NAMES:
            return Other(CONTEXT_VALUE)
        if name in ("true_value", "false_value"):
            return Other(SELECT)
        raise PortError(f"no pattern name {name!r}")

    def unary(self, operator: str, operand: object) -> object:  # noqa: PLR0911  # one case per class of operand
        """`-`, `!` or `~` of a pattern or predicate term."""
        if isinstance(operand, Other):
            return operand
        if operator == "!":
            if isinstance(operand, Unconstrained | OverflowTest):
                return Unconstrained()
            if isinstance(operand, TypeTest):
                return TypeTest(not operand.holds)
            if isinstance(operand, Bool):
                return Bool(("not", operand.formula))
            return Other(BOOLEAN)
        if operator == "-" and isinstance(operand, Int):
            return Int(negated(operand.expr))
        return Other(halide.BITWISE if operator == "~" else BOOLEAN)

    def binary(self, operator: str, left: object, right: object) -> object:  # noqa: PLR0911  # one case per class
        """A binary operator of patterns or predicate terms."""
        if other := first_other(left, right):
            return other
        if operator in ("&&", "||"):
            return conjunction(operator, left, right)
        if isinstance(left, DiffBound) or isinstance(right, DiffBound):
            return diff_relation(operator, left, right)
        if operator in ("&", "|", "^", "<<", ">>"):
            return Other(halide.BITWISE)
        a, b = as_int(left), as_int(right)
        if other := first_other(a, b):
            return other
        assert isinstance(a, Int)  # noqa: S101  # first_other found no Other
        assert isinstance(b, Int)  # noqa: S101
        if operator in RELATIONS:
            return Bool(("rel", operator, a.expr, b.expr))
        return Int(arithmetic(operator, a.expr, b.expr))

    def call(self, node: halide.Node) -> object:  # noqa: C901, PLR0911, PLR0912  # one case per helper
        """A pattern function or a predicate helper."""
        name, args = node.text.removeprefix("IRMatcher::"), node.args
        if name in ("fold", "can_prove"):
            return self.value(args[0])
        if name in ("min", "max"):
            values = [as_int(self.value(arg)) for arg in args]
            if other := first_other(*values):
                return other
            return Int(Op(name, tuple(value.expr for value in values)))  # ty: ignore[missing-union-attribute]
        if name in VECTOR_PATTERNS:
            return Other(VECTOR)
        if name == "select":
            return Other(SELECT)
        if name in ("likely", "likely_if_innermost"):
            return Other(CALL)
        if name in ("cast", "widen", "saturating_cast"):
            return Other(CAST)
        if name == "neg":
            return Other(BOOLEAN)
        if name == "Overflow":
            return Other(OVERFLOW)
        if name == "overflows":
            return OverflowTest()
        if name == "is_const":
            if len(args) == 2:
                return self.binary("==", self.value(args[0]), self.value(args[1]))
            return Unconstrained()
        if name in ("is_max_value", "is_min_value"):
            return Other(TYPE_LIMIT)
        if name in ("is_float", "is_uint"):
            return TypeTest(holds=False)
        if name in ("is_int", "is_scalar"):
            return TypeTest(holds=True)
        if name == "in_range":
            subject, low, high = (self.value(arg) for arg in args[:3])
            return self.binary("&&", self.binary("<=", low, subject), self.binary("<", subject, high))
        if name in ("linear_min_diff", "linear_max_diff", "min_diff", "max_diff"):
            if name.startswith("linear"):
                a, scale_a, b, scale_b = (as_int(self.value(arg)) for arg in args[:4])
            else:
                a, b = (as_int(self.value(arg)) for arg in args[:2])
                scale_a = scale_b = Int(1)
            if other := first_other(a, scale_a, b, scale_b):
                return other
            terms = [scaled(term.expr, scale.expr) for term, scale in ((a, scale_a), (b, scale_b))]  # ty: ignore[missing-union-attribute]
            return DiffBound(lower="min" in name, expr=Op("-", (terms[0], terms[1])))
        raise PortError(f"line {node.line}: no pattern function {name!r}")


def disjuncts(formula: Formula) -> list[list[Formula]] | None:
    """The conjunctions of relations whose disjunction is `formula`, or None if it has more than 8."""
    kind = formula[0]
    if kind == "rel":
        return [[formula]]
    if kind == "const":
        return [[]] if formula[1] else []
    if kind == "not":
        return disjuncts(negation(formula[1]))
    left, right = disjuncts(formula[1]), disjuncts(formula[2])
    if left is None or right is None:
        return None
    result = left + right if kind == "or" else [a + b for a, b in itertools.product(left, right)]
    return result if len(result) <= 8 else None


def rule_queries(lhs: object, rhs: object, facts: list[Formula]) -> list[Query]:
    """The queries of a rule under one conjunction of facts."""
    if other := first_other(lhs, rhs):
        raise SkipError(other.reason)
    try:
        if isinstance(lhs, Int) and isinstance(rhs, Int):
            return halide.equal_queries(lhs.expr, rhs.expr, facts, canon=False)
        if isinstance(lhs, Bool) and isinstance(rhs, Bool):
            return halide.equivalence_queries(lhs.formula, rhs.formula, facts)
    except SkipError as error:
        raise SkipError(SAME_TEXT if str(error) == UNCHANGED else str(error)) from error
    raise SkipError(BOOLEAN)


def operands(lhs: object) -> tuple[object, object] | None:
    """The two operands of the node a rule rewrites, which `a` and `b` name in its result."""
    if isinstance(lhs, Int) and isinstance(lhs.expr, Op) and len(lhs.expr.args) == 2:
        return Int(lhs.expr.args[0]), Int(lhs.expr.args[1])
    if isinstance(lhs, Bool) and lhs.formula[0] == "rel":
        return Int(lhs.formula[2]), Int(lhs.formula[3])
    if isinstance(lhs, Bool) and lhs.formula[0] in ("and", "or"):
        return Bool(lhs.formula[1]), Bool(lhs.formula[2])
    return None


def alternatives(predicate: object) -> list[list[Formula]]:
    """The conjunctions of relations whose disjunction a predicate is; a SkipError when it is none."""
    if isinstance(predicate, Unconstrained) or (isinstance(predicate, TypeTest) and predicate.holds):
        return [[]]
    if isinstance(predicate, TypeTest):
        raise SkipError(OTHER_TYPE)
    if isinstance(predicate, OverflowTest):
        raise SkipError(OVERFLOW)
    if isinstance(predicate, Other):
        raise SkipError(predicate.reason)
    found = disjuncts(predicate.formula) if isinstance(predicate, Bool) else None
    if found is None:
        raise SkipError(PREDICATE)
    if not found:
        raise SkipError(NEVER)
    return found


@dataclasses.dataclass(frozen=True)
class Rule:
    """A rule's two sides and facts: the facts around it, and one conjunction of facts per disjunct of its predicate."""

    lhs: Int | Bool
    rhs: Int | Bool
    given: tuple[Formula, ...]
    alternatives: tuple[tuple[Formula, ...], ...]


def rule(arguments: list[list[cpp.Token]], conditions: list[str]) -> Rule:
    """The rule of one `rewrite` call under the conditions around it.

    A SkipError when it does not apply to a signed integer of 32 bits or more, or reads what the corpus cannot state.
    """
    for condition in conditions:
        if condition not in CONDITIONS and condition != NONZERO_DIVISOR:
            raise PortError(f"no condition {condition!r}")
    if not all(CONDITIONS[condition] for condition in conditions if condition != NONZERO_DIVISOR):
        raise SkipError(OTHER_TYPE)
    nodes = [halide.parse(argument) for argument in arguments]
    lhs = PatternEvaluator().value(nodes[0])
    if isinstance(lhs, Other):
        raise SkipError(lhs.reason)
    evaluator = PatternEvaluator(operands(lhs))
    rhs = evaluator.value(nodes[1])
    if other := first_other(lhs, rhs):
        raise SkipError(other.reason)
    if not (isinstance(lhs, Int) and isinstance(rhs, Int)) and not (isinstance(lhs, Bool) and isinstance(rhs, Bool)):
        raise SkipError(BOOLEAN)
    given: list[Formula] = []
    if NONZERO_DIVISOR in conditions:
        divisor = operands(lhs)
        if divisor is None or not isinstance(divisor[1], Int):
            raise PortError("denominator_non_zero around a rule that divides by nothing")
        given.append(("rel", "!=", divisor[1].expr, 0))
    predicate = evaluator.value(nodes[2]) if len(nodes) > 2 else Unconstrained()
    return Rule(lhs, rhs, tuple(given), tuple(tuple(alternative) for alternative in alternatives(predicate)))


def translate(arguments: list[list[cpp.Token]], conditions: list[str]) -> list[Query]:
    """The queries of one rule under the conditions around it, with its constants as symbols."""
    found = rule(arguments, conditions)
    queries = []
    for alternative in found.alternatives:
        queries += rule_queries(found.lhs, found.rhs, [*found.given, *alternative])
    return queries


def matching(source: list[cpp.Token]) -> dict[int, int]:
    """Map each opening or closing bracket in `source` to the index of its matching bracket."""
    pairs: dict[int, int] = {}
    stack = []
    for index, token in enumerate(source):
        if token.kind == "punctuation" and token.text in "({[":
            stack.append(index)
        elif token.kind == "punctuation" and token.text in ")}]":
            opening = stack.pop()
            pairs[opening], pairs[index] = index, opening
    return pairs


def enclosing(source: list[cpp.Token], position: int, pairs: dict[int, int]) -> int:
    """The index of the innermost bracket that opens before `position` and closes after it, or -1."""
    index = position - 1
    while index >= 0:
        token = source[index]
        if token.kind == "punctuation" and token.text in ")}]":
            index = pairs[index]
        elif token.kind == "punctuation" and token.text in "({[":
            return index
        index -= 1
    return -1


def chain(source: list[cpp.Token], opening: int, position: int, pairs: dict[int, int]) -> list[str]:
    """The operands of the `&&` chain before the one that holds `position`, within the brackets at `opening`."""
    operands: list[list[cpp.Token]] = [[]]
    found: list[str] = []
    index = opening + 1
    while index < pairs[opening]:
        token = source[index]
        if index == position:
            return found
        if token.kind == "punctuation" and token.text in ("&&", "||", ",", ";"):
            found = [*found, " ".join(t.text for t in operands[-1])] if token.text == "&&" else []
            operands.append([])
        elif token.kind == "punctuation" and token.text in "({[":
            if pairs[index] > position:
                return found
            operands[-1] += source[index : pairs[index] + 1]
            index = pairs[index]
        else:
            operands[-1].append(token)
        index += 1
    return found


def operands_of(source: list[cpp.Token], opening: int, pairs: dict[int, int]) -> list[str]:
    """The operands of the `&&` chain in the brackets at `opening`, or the whole condition if it has an `||`."""
    operands: list[list[cpp.Token]] = [[]]
    index = opening + 1
    while index < pairs[opening]:
        token = source[index]
        if token.kind == "punctuation" and token.text == "||":
            return [" ".join(t.text for t in source[opening + 1 : pairs[opening]])]
        if token.kind == "punctuation" and token.text == "&&":
            operands.append([])
        elif token.kind == "punctuation" and token.text in "({[":
            operands[-1] += source[index : pairs[index] + 1]
            index = pairs[index]
        else:
            operands[-1].append(token)
        index += 1
    return [" ".join(t.text for t in operand) for operand in operands]


def conditions(source: list[cpp.Token], position: int, pairs: dict[int, int]) -> list[str]:
    """The conditions around the rewrite call at `position`, innermost first."""
    found = []
    while (opening := enclosing(source, position, pairs)) >= 0:
        token = source[opening]
        if token.text == "(":
            found += chain(source, opening, position, pairs)
        elif token.text == "{" and source[opening - 1].text == ")":
            head = pairs[opening - 1] - 1
            if source[head].text == "if":
                if source[head - 1].text == "else":
                    raise PortError(f"line {token.line}: a rule in an else branch")
                found += operands_of(source, head + 1, pairs)
        elif token.text == "{" and source[opening - 1].text == "else":
            raise PortError(f"line {token.line}: a rule in an else branch")
        position = opening
    return found


def parameter(source: list[cpp.Token], body: list[cpp.Token]) -> str:
    """The IR node type a `visit` function takes: the name after `const` in its parameters, or empty."""
    start = next(index for index, token in enumerate(source) if token is body[0]) if body else 0
    index = start - 2
    while index > 0 and source[index].text != "(":
        index -= 1
    words = [token.text for token in source[index + 1 : start - 1]]
    return words[words.index("const") + 1] if "const" in words else ""


def file_cases(
    checkout: pathlib.Path, file: str, queries_of: Callable[[list[list[cpp.Token]], list[str]], list[Query]] = translate
) -> list[Case]:
    """The rules of one upstream file in file order, each with the queries `queries_of` its arguments and conditions."""
    source = cpp.tokens_with_operators((checkout / file).read_text(), halide.OPERATORS)
    result = []
    for name, _line, body in halide.functions(source):
        test = f"{name}({parameter(source, body)})"
        pairs = matching(body)
        for index, token in enumerate(body[:-1]):
            if token.kind != "name" or token.text != "rewrite" or body[index + 1].text != "(":
                continue
            arguments = cpp.arguments(body, index + 1)
            try:
                queries = queries_of(arguments, conditions(body, index, pairs))
            except SkipError as error:
                result.append(Case(file, token.line, test, skipped=str(error)))
                continue
            result.append(Case(file, token.line, test, tuple(queries)))
    return result


def cases(checkout: pathlib.Path) -> list[Case]:
    """The rules of Halide's simplifier in `checkout`, in file order."""
    return [case for file in RULE_FILES for case in file_cases(checkout, file)]


PORT = Port(name="halide-rules", provenance=PROVENANCE, cases=cases)
