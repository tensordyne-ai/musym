# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates the rewrite rules of Halide's simplifier, with literal constants, into the corpus `halide-rule-instances`.

See bench/CORPORA.md, halide-rules and halide-rule-instances.

In Halide a constant wildcard (`c0` to `c5`) matches a literal only, so the simplifier
applies a rule to literal constants and evaluates its predicate on them; the corpus `halide-rules` states each rule
over symbolic constants, as a parametric theorem. This corpus states each rule as the simplifier applies it: twice,
with the constant wildcards replaced by literals. It reads the files of `halide_rules` and translates each rule as that
module does, then instantiates it:
- The assignments of the constant wildcards that a rule names, in its order of first appearance, run through
  `CANDIDATES` in order of the sum of the candidates' positions, then lexicographically, up to a sum of
  `MOST_POSITIONS`. The candidates put 1, -1 and 0 last, at which an operation such as `x*1`, `x*0` or `x / 1` drops
  an operand. Different wildcards can take the same value. The first assignment sets them all to 2.
- An assignment fits when no division in the rule or its facts divides by zero, each fact of constants only holds
  under Halide's semantics (Euclidean `/` and `%`), and the other facts of one disjunct of the predicate hold at a point
  of a small grid of integers, also with each side of a rule between relations that its queries take as facts.
- An assignment does not fit when its instance claims nothing: the two sides of the rule print alike (`same text` in
  `halide_rules`), the two sides of a query's relation print alike, such as `min(x, 2) < min(x, 2)`, or a query's
  relation prints as one of its facts or as the negation of one, either side first, such as `2 < x` under `x <= 2`.
- Keep the first `INSTANCES` qualifying assignments that produce a new query. Different assignments can coincide:
  for example, `x % -2` and `x % 2` are equivalent in Halide.
- After the substitution, each operation of literals only is folded, as `fold` in the rule does, and a formula of
  literals only is `true` or `false`. A fact of literals only, which holds, is left out; the others are the facts of
  the instance. A divisor is then a literal, mapped by its sign as in the module `halide`.
- The queries are those of `halide_rules` for the instance: `prove lhs == rhs` with `True`, or the queries of an
  equivalence.
Skipped cases, by reason, besides those of `halide_rules`:
- `no constant`: the rule names no constant wildcard; `halide-rules` holds it as it is.
- `constant fold`: the rule's left side holds constants only, such as `c0 + c1`; an instance is a literal.
- `no instance`: no assignment of the search fits.
"""

import itertools
import pathlib
from collections.abc import Iterator

from musym_bench.corpus import tokenize
from musym_bench.ports import cpp, halide_rules
from musym_bench.ports.base import Case, Expr, Op, Port, PortError, Query
from musym_bench.ports.halide import (
    NEGATED,
    Bool,
    Formula,
    Int,
    SkipError,
    conjuncts,
    formula_exprs,
    negation,
    symbols,
)

# The literals a constant wildcard takes, in the order of preference.
CANDIDATES = (2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 1, -1, 0)
MOST_POSITIONS = 16
INSTANCES = 2
# Candidate symbol values and the maximum number of grid points to try when checking facts.
GRID = (0, 1, -1, 2, -2, 3, -3, 4, -4)
MOST_POINTS = 20_000
CONSTANT_WILDCARDS = ("c0", "c1", "c2", "c3", "c4", "c5")
# The operator of a relation with its sides swapped: `a < b` is `b > a`.
SWAPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}

NO_CONSTANT = "no constant"
CONSTANT_FOLD = "constant fold"
NO_INSTANCE = "no instance"


class ZeroDivisorError(Exception):
    """A division by zero in an instance: the simplifier folds such a division before any rule applies."""


def positions(total: int, count: int) -> Iterator[tuple[int, ...]]:
    """The tuples of `count` candidate positions that sum to `total`, lexicographically."""
    if count == 1:
        if total < len(CANDIDATES):
            yield (total,)
        return
    for first in range(min(total, len(CANDIDATES) - 1) + 1):
        for rest in positions(total - first, count - 1):
            yield (first, *rest)


def assignments(names: list[str]) -> Iterator[dict[str, int]]:
    """The assignments of `names` that the search tries, in order."""
    for total in range(MOST_POSITIONS + 1):
        for chosen in positions(total, len(names)):
            yield {name: CANDIDATES[index] for name, index in zip(names, chosen, strict=True)}


def euclidean(name: str, a: int, b: int) -> int:
    """Halide's Euclidean `a / b` or `a % b` for `b != 0`: the remainder is nonnegative."""
    if b == 0:
        raise ZeroDivisorError
    remainder = a % abs(b)
    return (a - remainder) // b if name == "ediv" else remainder


def value(expr: Expr, env: dict[str, int]) -> int:
    """The value of a Halide integer expression, with Halide's semantics, where each symbol has its value in `env`."""
    if isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        return env[expr]
    args = [value(arg, env) for arg in expr.args]
    if expr.name in ("ediv", "emod"):
        return euclidean(expr.name, args[0], args[1])
    operations = {
        "+": lambda: sum(args),
        "-": lambda: args[0] - args[1],
        "*": lambda: args[0] * args[1],
        "neg": lambda: -args[0],
        "min": lambda: min(args),
        "max": lambda: max(args),
        "abs": lambda: abs(args[0]),
    }
    return operations[expr.name]()


def holds(formula: Formula, env: dict[str, int]) -> bool:
    """Whether a formula holds where each symbol has its value in `env`."""
    kind = formula[0]
    if kind == "const":
        return formula[1]
    if kind == "not":
        return not holds(formula[1], env)
    if kind in ("and", "or"):
        parts = (holds(formula[1], env), holds(formula[2], env))
        return all(parts) if kind == "and" else any(parts)
    a, b = value(formula[2], env), value(formula[3], env)
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[formula[1]]


def substituted(expr: Expr, env: dict[str, int]) -> Expr:
    """`expr` with each constant of `env` replaced and each operation of literals folded.

    A ZeroDivisorError when a division divides by the literal zero.
    """
    if isinstance(expr, str):
        return env.get(expr, expr)
    if isinstance(expr, int):
        return expr
    args = tuple(substituted(arg, env) for arg in expr.args)
    if expr.name in ("ediv", "emod") and args[1] == 0:
        raise ZeroDivisorError
    folded = Op(expr.name, args)
    return value(folded, {}) if all(isinstance(arg, int) for arg in args) else folded


def symbols_of(formula: Formula) -> Iterator[str]:
    """The symbols of a formula."""
    for expr in formula_exprs(formula):
        yield from symbols(expr)


def substituted_formula(formula: Formula, env: dict[str, int]) -> Formula:
    """A formula with the constants of `env` replaced; a part of literals only becomes `true` or `false`."""
    kind = formula[0]
    if kind == "const":
        return formula
    if kind == "rel":
        result = ("rel", formula[1], substituted(formula[2], env), substituted(formula[3], env))
        return ("const", holds(result, {})) if not any(symbols_of(result)) else result
    if kind == "not":
        inner = substituted_formula(formula[1], env)
        return ("const", not inner[1]) if inner[0] == "const" else ("not", inner)
    left, right = substituted_formula(formula[1], env), substituted_formula(formula[2], env)
    absorbing = kind == "or"  # `true` absorbs a disjunction, `false` a conjunction
    for part, other in ((left, right), (right, left)):
        if part[0] == "const":
            return part if part[1] == absorbing else other
    return (kind, left, right)


def satisfiable(facts: list[Formula]) -> bool:
    """Whether the facts hold at some point of the grid; facts without symbols hold or fail as they are."""
    names = list(dict.fromkeys(name for fact in facts for name in symbols_of(fact)))
    size = len(GRID)
    while size > 1 and size ** len(names) > MOST_POINTS:
        size -= 1
    for point in itertools.product(GRID[:size], repeat=len(names)):
        env: dict[str, int] = dict(zip(names, point, strict=True))
        try:
            if all(holds(fact, env) for fact in facts):
                return True
        except ZeroDivisorError:
            continue
    return False


def fact_lists(lhs: Int | Bool, rhs: Int | Bool, facts: list[Formula]) -> list[list[Formula]]:
    """The fact lists of the queries of a rule (module `halide`): each must hold somewhere, or a query says nothing.

    An equivalence of relations takes each side as facts of the queries on the other, so an instance whose side
    never holds, such as `floordiv(x + 2, 2)*2 < x`, gives queries under contradicting facts.
    """
    if isinstance(lhs, Int) or isinstance(rhs, Int):
        return [facts]
    before, after = lhs.formula, rhs.formula
    if after[0] == "const":
        parts = conjuncts(before)
        if parts:
            return [facts if after[1] else [*facts, *parts[:-1]]]
        failures = conjuncts(negation(before)) or []
        return [[*facts, *failures[:-1]] if after[1] else facts]
    for left, right in ((before, after), (negation(before), negation(after))):
        old, new = conjuncts(left), conjuncts(right)
        if old is not None and new is not None:
            return [[*facts, *old], [*facts, *new]]
    return [facts]


def relation(text: str) -> tuple[str, str, str]:
    """A relation of the corpus syntax as its left side, operator and right side, each side as tokens joined by spaces.

    Raise PortError unless the text contains exactly one comparison operator.
    """
    tokens = tokenize(text) or []
    found = [index for index, token in enumerate(tokens) if token in NEGATED]
    if len(found) != 1:
        raise PortError(f"not one relation: {text!r}")
    index = found[0]
    return " ".join(tokens[:index]), tokens[index], " ".join(tokens[index + 1 :])


def claims_nothing(query: Query) -> bool:
    """Whether the two sides of a query's relation print alike, or it prints as a fact or a fact's negation.

    Either side of a relation may come first: `2 < x` prints as `x > 2`, the negation of the fact `x <= 2`.
    """
    left, operator, right = relation(query.text)
    if left == right:
        return True
    spellings = {(left, operator, right), (right, SWAPPED[operator], left)}
    for fact in query.facts:
        a, fact_operator, b = relation(fact)
        if {(a, fact_operator, b), (a, NEGATED[fact_operator], b)} & spellings:
            return True
    return False


def instance(rule: halide_rules.Rule, env: dict[str, int]) -> list[Query] | None:
    """The queries of the rule with the constants of `env`, or None when the assignment does not fit the rule."""
    try:
        lhs, rhs = (
            Int(substituted(side.expr, env)) if isinstance(side, Int) else Bool(substituted_formula(side.formula, env))
            for side in (rule.lhs, rule.rhs)
        )
        given = [substituted_formula(fact, env) for fact in rule.given]
        alternatives = [[substituted_formula(fact, env) for fact in alternative] for alternative in rule.alternatives]
    except ZeroDivisorError:
        return None
    if any(fact == ("const", False) for fact in given):
        return None
    queries: list[Query] = []
    for alternative in alternatives:
        facts = [fact for fact in [*given, *alternative] if fact != ("const", True)]
        if ("const", False) in facts or not all(satisfiable(found) for found in fact_lists(lhs, rhs, facts)):
            continue
        try:
            stated = halide_rules.rule_queries(lhs, rhs, facts)
        except SkipError as error:
            if str(error) == halide_rules.SAME_TEXT:
                return None
            raise
        if any(claims_nothing(query) for query in stated):
            return None
        queries += stated
    return queries or None


def instantiated(arguments: list[list[cpp.Token]], conditions: list[str]) -> list[Query]:
    """Return queries for the first `INSTANCES` qualifying instances. Raise SkipError if none qualify."""
    rule = halide_rules.rule(arguments, conditions)
    formulas = [*rule.given, *(fact for alternative in rule.alternatives for fact in alternative)]
    exprs = [side.expr if isinstance(side, Int) else side.formula for side in (rule.lhs, rule.rhs)]
    names: list[str] = []
    for item in [*exprs, *formulas]:
        names += symbols(item) if not isinstance(item, tuple) else symbols_of(item)
    constants = [name for name in dict.fromkeys(names) if name in CONSTANT_WILDCARDS]
    if not constants:
        raise SkipError(NO_CONSTANT)
    lhs_symbols = symbols(rule.lhs.expr) if isinstance(rule.lhs, Int) else symbols_of(rule.lhs.formula)
    if all(name in CONSTANT_WILDCARDS for name in lhs_symbols):
        raise SkipError(CONSTANT_FOLD)
    queries: list[Query] = []
    found = 0
    for env in assignments(constants):
        result = instance(rule, env)
        if result is not None and not set(result) <= set(queries):
            queries += result
            found += 1
            if found == INSTANCES:
                break
    if not found:
        raise SkipError(NO_INSTANCE)
    return list(dict.fromkeys(queries))


def cases(checkout: pathlib.Path) -> list[Case]:
    """The instances of the rules of Halide's simplifier in `checkout`, in file order."""
    return [case for file in halide_rules.RULE_FILES for case in halide_rules.file_cases(checkout, file, instantiated)]


PORT = Port(name="halide-rule-instances", provenance=halide_rules.PROVENANCE, cases=cases)
