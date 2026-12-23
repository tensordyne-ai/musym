# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""The answerer runs corpus queries through TVM's arithmetic analyzer (`tvm.sym.Analyzer`).

Each pass uses one Analyzer per distinct fact list and answers its queries in file order.
With --z3, each proof that asks z3 uses a fresh Analyzer.
TVM's index rewrites assume int64 arithmetic never overflows. Overflow can invalidate answers.

TVM recognizes only certain constraint forms. The answerer puts literals on the right,
isolates single-symbol bounds and binds symbols whose bounds meet. It solves each equality
for the first symbol in name order that occurs once with coefficient 1 or -1.

The answerer keeps both original and substituted constraints because a binding alone can
lose bounds on the symbol. It enters all constraints before binding so TVM sees the bounds
on the expression at binding time. Bindings override residues recorded by mod(s, k) == c
because TVM raises without the override.

The answerer clears literal denominators in comparisons and uses floor division for quotients
known to be integral wherever defined. These include exactdiv, symbol bindings and whole
range, sign and canon expressions. bench/ADAPTERS.md describes the translation rules.

Results use the answer file format described in bench/TOOLS.md. The summary counts failures by reason.
  !unparsed    The query or a fact failed to parse.
  !unsupported A query or fact passes a potentially fractional value to abs, mod, min or max,
               or compares a potentially fractional quotient whose denominator is symbolic.
               Other causes include a TVM literal with magnitude above 2^63 - 1, an exponent
               outside [-64, 64], division by literal zero, facts that fold to false, a canonical
               form the answer syntax cannot express or a TVM exception.
  !timeout     TVM's built-in z3 can exceed its resource limit. With --z3, the deadline kills
               the child process, the query takes the deadline as its time and later passes skip it.

With --z3, the answerer retries open proofs at ProofStrength.SYMBOLIC_BOUND. An answer that
changes between passes is an error.

Call time is a lower bound. For prove, the answerer times the deciding can_prove call or the
first if none decides. It times simplify for canon and const_int_bound on the original
expression for range and sign. Full time includes all analyzer calls and the setup of a fresh
Analyzer for z3. The first answered query per fact list also includes fact encoding and the setup
of the shared Analyzer. The answerer keeps the fastest call, full and setup times separately.
Both modes exclude parsing, query translation and printing.
"""

# ruff: noqa: T201  # a command-line tool that prints a summary

import argparse
import contextlib
import dataclasses
import importlib
import math
import multiprocessing
import pathlib
import re
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, cast

from musym_bench.answers import Answer, Setup, sign_of, write_answers
from musym_bench.corpus import read_corpus, tokenize

# Import dynamically because the type checker runs without the `tvm` extra.
sym: Any = importlib.import_module("tvm.sym")
T: Any = importlib.import_module("tvm.tirx")

FORK = multiprocessing.get_context("fork")
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
INT64_MAX = 2**63 - 1
MAX_EXPONENT = 64
NEGATED = {"==": "!=", "!=": "==", "<=": ">", ">": "<=", "<": ">=", ">=": "<"}
MIRRORED = {"==": "==", "!=": "!=", "<=": ">=", ">=": "<=", "<": ">", ">": "<"}
RELATIONS: dict[str, Callable[[Any, Any], Any]] = {
    "==": T.EQ,
    "!=": T.NE,
    "<=": T.LE,
    ">=": T.GE,
    "<": T.LT,
    ">": T.GT,
}
EXTENSIONS = (
    sym.Extension.TransitivelyProveInequalities
    | sym.Extension.ConvertBooleanToAndOfOrs
    | sym.Extension.ApplyConstraintsToBooleanBranches
    | sym.Extension.ComparisonOfProductAndSum
)

# A parsed expression: an integer literal, a symbol name, or an operation and its operands. The operations are `+`,
# `-`, `*`, `/` (a rational quotient), `exactdiv` (a quotient defined only where it is an integer), `neg`, `**` (with an
# integer exponent), `floor`, `ceiling`, `truncate`, `abs`, `mod`, `min` and `max`.
Node = int | str | tuple
# A parsed relation: its operator and sides, or a truth value.
Relation = tuple[str, Node, Node] | bool


class UnparsedError(Exception):
    """Neither musym nor core syntax matches the input."""


class UnsupportedError(Exception):
    """The answerer cannot encode the input or print the result."""


def quotient(name: str) -> Callable[..., Node]:
    """Parse core division calls like `ceildiv(a, b)` as `ceiling(a/b)`."""
    return lambda a, b: (name, ("/", a, b))


# Both syntaxes share node constructors. None allows any positive arity.
FUNCTIONS: dict[str, tuple[int | None, Callable[..., Node]]] = {
    "floor": (1, lambda a: ("floor", a)),
    "ceiling": (1, lambda a: ("ceiling", a)),
    "truncate": (1, lambda a: ("truncate", a)),
    "abs": (1, lambda a: ("abs", a)),
    "Abs": (1, lambda a: ("abs", a)),
    "mod": (2, lambda a, b: ("mod", a, b)),
    "Mod": (2, lambda a, b: ("mod", a, b)),
    "floordiv": (2, quotient("floor")),
    "ceildiv": (2, quotient("ceiling")),
    "truncdiv": (2, quotient("truncate")),
    "exactdiv": (2, lambda a, b: ("exactdiv", a, b)),
    "min": (None, lambda *a: ("min", *a)),
    "Min": (None, lambda *a: ("min", *a)),
    "max": (None, lambda *a: ("max", *a)),
    "Max": (None, lambda *a: ("max", *a)),
}


def literal_value(node: Node) -> int | None:
    """The value of a literal or a negated literal, else None."""
    if isinstance(node, int):
        return node
    if isinstance(node, tuple) and node[0] == "neg":
        value = literal_value(node[1])
        return None if value is None else -value
    return None


class Parser:
    """Reads musym's printed syntax and the core's into nodes, without simplifying."""

    def relation(self, text: str) -> Relation:
        """A relation, or true or false."""
        if text in ("True", "False"):
            return text == "True"
        self.start(text)
        left = self.sum()
        operator = self.next()
        if operator not in RELATIONS:
            raise UnparsedError(text)
        result = (operator, left, self.sum())
        self.end(text)
        return result

    def expression(self, text: str) -> Node:
        """An integer expression."""
        self.start(text)
        result = self.sum()
        self.end(text)
        return result

    def start(self, text: str) -> None:
        """Splits `text` into tokens."""
        tokens = tokenize(text)
        if tokens is None:
            raise UnparsedError(text)
        self.tokens, self.position = tokens, 0

    def next(self) -> str:
        """Consumes the next token."""
        token = self.peek()
        self.position += 1
        return token

    def peek(self) -> str:
        """Return an empty string at end of input."""
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def expect(self, token: str) -> None:
        """Consumes `token`, or fails."""
        if self.next() != token:
            raise UnparsedError(token)

    def end(self, text: str) -> None:
        """Fails unless every token was read."""
        if self.position != len(self.tokens):
            raise UnparsedError(text)

    def sum(self) -> Node:
        """A sum of terms."""
        result = self.term()
        while self.peek() in ("+", "-"):
            result = (self.next(), result, self.term())
        return result

    def term(self) -> Node:
        """Parse products and rational quotients of powers."""
        result = self.power()
        while self.peek() in ("*", "/"):
            result = (self.next(), result, self.power())
        return result

    def power(self) -> Node:
        """Parse unary signs outside the power so `-x**2` means `-(x**2)`."""
        if self.peek() in ("+", "-"):
            return self.power() if self.next() == "+" else ("neg", self.power())
        base = self.atom()
        if self.peek() != "**":
            return base
        self.next()
        exponent = literal_value(self.power())
        if exponent is None:
            raise UnparsedError("non-integer exponent")
        return ("**", base, exponent)

    def atom(self) -> Node:
        """A literal, a symbol, a parenthesized sum or a call."""
        token = self.next()
        if token.isdigit():
            return int(token)
        if token == "(":  # noqa: S105  # a token, not a password
            result = self.sum()
            self.expect(")")
            return result
        if not NAME.fullmatch(token):
            raise UnparsedError(token)
        if self.peek() != "(":
            return token
        self.next()
        arguments = [self.sum()]
        while self.peek() == ",":
            self.next()
            arguments.append(self.sum())
        self.expect(")")
        arity, build = FUNCTIONS.get(token, (0, None))
        if build is None or arity not in (None, len(arguments)):
            raise UnparsedError(token)
        return build(*arguments)


def integral(node: Node) -> bool:
    """Check whether syntax alone guarantees an integer wherever `node` is defined."""
    if not isinstance(node, tuple) or node[0] in ("floor", "ceiling", "truncate", "exactdiv"):
        return True
    if node[0] == "/" or (node[0] == "**" and node[2] < 0):
        return False
    return all(integral(operand) for operand in node[1:])


def symbols(node: Node | Relation) -> set[str]:
    """The symbols of an expression or a relation."""
    if isinstance(node, str):
        return {node}
    if isinstance(node, tuple):
        return set().union(*(symbols(operand) for operand in node[1:] if not isinstance(operand, bool)))
    return set()


def substituted(node: Any, values: dict[str, Node]) -> Any:
    """Substitute once, leaving symbols in the replacement expressions intact."""
    if isinstance(node, str):
        return values.get(node, node)
    if isinstance(node, tuple):
        return (node[0], *(substituted(operand, values) for operand in node[1:]))
    return node


def linear_terms(node: Node, factor: int, terms: list[tuple[int, Node]]) -> None:
    """Appends the terms of `factor*node` as coefficient and operand, with the operand 1 for a literal.

    Split sums, differences, negations and products with a literal. Keep other operands intact.
    """
    if isinstance(node, int):
        terms.append((factor * node, 1))
    elif isinstance(node, tuple) and node[0] in ("+", "-"):
        linear_terms(node[1], factor, terms)
        linear_terms(node[2], factor if node[0] == "+" else -factor, terms)
    elif isinstance(node, tuple) and node[0] == "neg":
        linear_terms(node[1], -factor, terms)
    elif isinstance(node, tuple) and node[0] == "*" and (scale := literal_value(node[1])) is not None:
        linear_terms(node[2], factor * scale, terms)
    elif isinstance(node, tuple) and node[0] == "*" and (scale := literal_value(node[2])) is not None:
        linear_terms(node[1], factor * scale, terms)
    else:
        terms.append((factor, node))


def difference_terms(relation: tuple[str, Node, Node]) -> list[tuple[int, Node]]:
    """The terms of the relation's left side minus its right side."""
    terms: list[tuple[int, Node]] = []
    linear_terms(relation[1], 1, terms)
    linear_terms(relation[2], -1, terms)
    return terms


def sum_terms(terms: list[tuple[int, Node]]) -> Node:
    """Use subtraction because TVM matches `a - b` but misses `a + b*(-1)`."""
    result: Node | None = None
    # Start with a positive term when possible to avoid a leading negation.
    for coefficient, operand in sorted(terms, key=lambda term: term[0] < 0):
        size = abs(coefficient)
        term: Node = size if operand == 1 else operand if size == 1 else ("*", size, operand)
        if result is None:
            result = term if coefficient >= 0 else ("neg", term)
        else:
            result = ("+" if coefficient >= 0 else "-", result, term)
    return 0 if result is None else result


def solve(equality: tuple[str, Node, Node]) -> tuple[str, Node] | None:
    """Solve for the first symbol by name that occurs once with coefficient 1 or -1, if any.

    The symbol is integral. Mark a rational expression as exact by dividing it by 1 so that
    substitution preserves that guarantee inside integer operations.
    """
    terms = difference_terms(equality)
    for name in sorted(symbols(equality)):
        own = [(coefficient, operand) for coefficient, operand in terms if operand == name]
        others = [(coefficient, operand) for coefficient, operand in terms if operand != name]
        if len(own) == 1 and own[0][0] in (1, -1) and all(name not in symbols(operand) for _c, operand in others):
            # c*name + others == 0, so name == -others/c.
            value = sum_terms([(-coefficient * own[0][0], operand) for coefficient, operand in others])
            return name, value if integral(value) else ("exactdiv", value, 1)
    return None


def bound(relation: tuple[str, Node, Node]) -> tuple[str, int | None, int | None] | None:
    """Extract integer bounds on one symbol. Return None for `!=` or if the relation cannot be reduced to bounds.

    Raises UnsupportedError for an equality without an integer solution.
    """
    operator = relation[0]
    terms = difference_terms(relation)
    names = {operand for _coefficient, operand in terms if operand != 1}
    name = next(iter(names)) if len(names) == 1 else None
    if operator == "!=" or not isinstance(name, str):
        return None
    scale = sum(coefficient for coefficient, operand in terms if operand == name)
    offset = sum(coefficient for coefficient, operand in terms if operand == 1)
    if scale == 0:
        return None
    # scale*name + offset OP 0.
    if operator == "==":
        if offset % scale:
            raise UnsupportedError("facts fold to false")
        return name, -offset // scale, -offset // scale
    # Over the integers, `v < 0` is `v + 1 <= 0` and `v > 0` is `v - 1 >= 0`.
    offset += {"<": 1, ">": -1}.get(operator, 0)
    # Python rounds // down for either sign of scale, so ceil(-offset/scale) = -(offset // scale).
    if (operator in ("<", "<=")) == (scale > 0):
        return name, None, -offset // scale
    return name, -(offset // scale), None


class Translator:
    """Builds TVM expressions over one `int64` variable per symbol."""

    def __init__(self) -> None:
        self.variables: dict[str, Any] = {}

    def variable(self, name: str) -> Any:
        """Reuse one TVM variable per symbol across facts and queries."""
        if name not in self.variables:
            self.variables[name] = T.Var(name, "int64")
        return self.variables[name]

    @staticmethod
    def literal(value: int) -> Any:
        """Reject values outside the symmetric range [-INT64_MAX, INT64_MAX]."""
        if not -INT64_MAX <= value <= INT64_MAX:
            raise UnsupportedError("literal magnitude exceeds 2^63 - 1")
        return T.IntImm("int64", value)

    def tvm(self, value: Any) -> Any:
        """`value`, a Python integer or a TVM expression, as a TVM expression."""
        return self.literal(value) if isinstance(value, int) else value

    @staticmethod
    def folded(value: Any) -> Any:
        """Convert folded literals back to Python integers so subsequent arithmetic cannot wrap around."""
        return int(value.value) if isinstance(value, T.IntImm) else value

    def times(self, a: Any, b: Any) -> Any:
        """Multiply literal operands in Python to avoid int64 overflow."""
        if isinstance(a, int) and isinstance(b, int):
            return a * b
        if isinstance(a, int) and a == 1:
            return b
        if isinstance(b, int) and b == 1:
            return a
        return self.folded(self.tvm(a) * self.tvm(b))

    def plus(self, a: Any, b: Any, sign: int) -> Any:
        """`a + sign*b` of two Python integers or TVM expressions."""
        if isinstance(a, int) and isinstance(b, int):
            return a + sign * b
        return self.folded(self.tvm(a) + self.tvm(b) if sign > 0 else self.tvm(a) - self.tvm(b))

    def fraction(self, node: Node) -> tuple[Any, Any]:  # noqa: C901, PLR0911, PLR0912  # one branch per node
        """`node` as a numerator and a denominator, each a Python integer or a TVM expression.

        Keep literal denominators positive so clearing them preserves inequalities. Fold only literal arithmetic.
        """
        if isinstance(node, int):
            return node, 1
        if isinstance(node, str):
            return self.variable(node), 1
        operation = node[0]
        if operation in ("+", "-"):
            (a, b), (c, d) = self.fraction(node[1]), self.fraction(node[2])
            sign = 1 if operation == "+" else -1
            if isinstance(b, int) and isinstance(d, int):
                common = math.lcm(b, d)
                return self.plus(self.times(common // b, a), self.times(common // d, c), sign), common
            return self.plus(self.times(a, d), self.times(c, b), sign), self.times(b, d)
        if operation == "neg":
            a, b = self.fraction(node[1])
            return -a, b
        if operation == "*":
            (a, b), (c, d) = self.fraction(node[1]), self.fraction(node[2])
            return self.reduced(self.times(a, c), self.times(b, d))
        if operation in ("/", "exactdiv"):
            (a, b), (c, d) = self.fraction(node[1]), self.fraction(node[2])
            if isinstance(c, int) and c == 0:
                raise UnsupportedError("division by zero")
            return self.reduced(self.times(a, d), self.times(b, c))
        if operation == "**":
            return self.power(node[1], node[2])
        if operation in ("floor", "ceiling", "truncate"):
            return self.rounded(operation, *self.fraction(node[1])), 1
        if operation == "abs":
            value = self.integer(node[1])
            return (abs(value) if isinstance(value, int) else T.max(value, -value)), 1
        if operation == "mod":
            divisor = self.integer(node[2])
            if isinstance(divisor, int) and divisor == 0:
                raise UnsupportedError("division by zero")
            return self.folded(T.floormod(self.tvm(self.integer(node[1])), self.tvm(divisor))), 1
        result = self.tvm(self.integer(node[1]))
        for operand in node[2:]:
            result = (T.min if operation == "min" else T.max)(result, self.tvm(self.integer(operand)))
        return self.folded(result), 1

    def reduced(self, numerator: Any, denominator: Any) -> tuple[Any, Any]:
        """The fraction with a positive literal denominator, in lowest terms when both parts are literals."""
        if isinstance(denominator, int) and denominator < 0:
            numerator, denominator = -numerator, -denominator
        if isinstance(numerator, int) and isinstance(denominator, int):
            divisor = math.gcd(numerator, denominator)
            return numerator // divisor, denominator // divisor
        return numerator, denominator

    def power(self, base: Node, exponent: int) -> tuple[Any, Any]:
        """`base**exponent` as a repeated product, or its reciprocal for a negative exponent."""
        if abs(exponent) > MAX_EXPONENT:
            raise UnsupportedError("exponent outside [-64, 64]")
        a, b = self.fraction(base)
        numerator: Any = 1
        denominator: Any = 1
        for _ in range(abs(exponent)):
            numerator, denominator = self.times(numerator, a), self.times(denominator, b)
        if exponent >= 0:
            return numerator, denominator
        if isinstance(numerator, int) and numerator == 0:
            raise UnsupportedError("division by zero")
        return self.reduced(denominator, numerator)

    def rounded(self, rounding: str, numerator: Any, denominator: Any) -> Any:
        """The quotient of a fraction rounded down, up or toward zero, as a Python integer or a TVM expression."""
        if isinstance(denominator, int) and denominator == 1:
            return numerator
        if isinstance(numerator, int) and isinstance(denominator, int):
            down = numerator // denominator
            exact = numerator % denominator == 0
            return down if rounding == "floor" or exact or (rounding == "truncate" and numerator > 0) else down + 1
        a, b = self.tvm(numerator), self.tvm(denominator)
        if rounding == "floor":
            return self.folded(T.floordiv(a, b))
        # TVM's ceildiv assumes b > 0. Negating floor(-a/b) works for either sign.
        return self.folded(-T.floordiv(-a, b) if rounding == "ceiling" else T.truncdiv(a, b))

    def integer(self, node: Node) -> Any:
        """`node`, an operand that must be an integer, as a Python integer or a TVM expression."""
        numerator, denominator = self.fraction(node)
        if not (isinstance(denominator, int) and denominator == 1) and not integral(node):
            raise UnsupportedError("a non-integer operand")
        return self.rounded("floor", numerator, denominator)

    def expression(self, node: Node) -> Any:
        """Whole queries and symbol values are integral wherever defined, so floor division is exact."""
        return self.tvm(self.rounded("floor", *self.fraction(node)))

    def side(self, node: Node) -> tuple[Any, int]:
        """A side of a relation as a numerator and a positive literal denominator."""
        numerator, denominator = self.fraction(node)
        if isinstance(denominator, int):
            return numerator, denominator
        if not integral(node):
            raise UnsupportedError("fractional comparison with a symbolic denominator")
        return self.rounded("floor", numerator, denominator), 1

    def relation(self, relation: tuple[str, Node, Node]) -> Any:
        """`relation` as a TVM comparison with a literal side on the right, or a Python bool for two literals."""
        operator, left, right = relation
        (a, b), (c, d) = self.side(left), self.side(right)
        # Multiplying through by the positive literal denominators keeps the relation.
        a, c = self.times(a, d), self.times(c, b)
        if isinstance(a, int) and isinstance(c, int):
            return {"==": a == c, "!=": a != c, "<=": a <= c, ">=": a >= c, "<": a < c, ">": a > c}[operator]
        if isinstance(a, int):
            operator, a, c = MIRRORED[operator], c, a
        return RELATIONS[operator](self.tvm(a), self.tvm(c))


@dataclasses.dataclass(frozen=True)
class Limits:
    """Limit z3 resources per `can_prove` call and wall time in seconds per preparation or query.

    The default resource limit is the one TVM sets.
    """

    rlimit: int = 10_000
    deadline: float = 60


@dataclasses.dataclass
class Prepared:
    """An `Analyzer` holding one fact list, the scopes of its constraints, and the variable of each symbol."""

    facts: list[tuple[str, Node, Node]]
    analyzer: Any
    scopes: contextlib.ExitStack
    translator: Translator
    z3: Limits | None


def parse_facts(parser: Parser, facts: list[str]) -> list[tuple[str, Node, Node]]:
    """Skip integer domain facts because all symbols are already integers."""
    relations = []
    for fact in facts:
        if fact.startswith("Contains("):
            if not fact.endswith(", Integers)"):
                raise UnsupportedError("a domain other than the integers")
            continue
        relation = parser.relation(fact)
        if relation is False:
            raise UnsupportedError("facts fold to false")
        if relation is not True:
            relations.append(relation)
    return relations


def solved_bindings(facts: list[tuple[str, Node, Node]]) -> dict[str, Node]:
    """Substitute each solution into earlier bindings and later equalities."""
    bindings: dict[str, Node] = {}
    for fact in facts:
        solved = solve(substituted(fact, bindings)) if fact[0] == "==" else None
        if solved is not None:
            name, value = solved
            bindings = {bound_name: substituted(old, {name: value}) for bound_name, old in bindings.items()}
            bindings[name] = value
    return bindings


def encode(
    facts: list[tuple[str, Node, Node]],
) -> tuple[list[tuple[str, Node, Node]], dict[str, Node]]:
    """Keep both forms of each constraint because binding a symbol can lose its original bounds."""
    bindings = solved_bindings(facts)
    stated = list(dict.fromkeys(facts + [substituted(fact, bindings) for fact in facts]))
    constraints: list[tuple[str, Node, Node]] = []
    lows: dict[str, int] = {}
    highs: dict[str, int] = {}
    for fact in stated:
        ends = bound(fact)
        if ends is None:
            constraints.append(fact)
            continue
        name, low, high = ends
        if low is not None:
            lows[name] = max(low, lows.get(name, low))
        if high is not None:
            highs[name] = min(high, highs.get(name, high))
    for name in sorted(lows.keys() | highs.keys()):
        low, high = lows.get(name), highs.get(name)
        if low is not None and high is not None and low > high:
            raise UnsupportedError("facts fold to false")
        constraints += [(">=", name, low)] if low is not None else []
        constraints += [("<=", name, high)] if high is not None else []
        if low is not None and low == high and name not in bindings:
            # Recompute substitutions so other facts also use the newly determined value.
            return encode([*facts, ("==", name, low)])
    return constraints, bindings


def prepare(facts: list[tuple[str, Node, Node]], z3: Limits | None) -> Prepared:
    """Load the facts into a fresh analyzer. The caller must close its constraint scopes."""
    constraints, bindings = encode(facts)
    translator = Translator()
    relations = [translator.relation(constraint) for constraint in constraints]
    if any(relation is False for relation in relations):
        raise UnsupportedError("facts fold to false")
    values = [(translator.variable(name), translator.expression(value)) for name, value in bindings.items()]
    analyzer = sym.Analyzer()
    if z3:
        analyzer.enabled_extensions = EXTENSIONS
        analyzer.set_z3_rlimit(z3.rlimit)
    scopes = contextlib.ExitStack()
    try:
        # TVM uses the bounds known at binding time, so enter every constraint first.
        for relation in relations:
            if relation is not True:
                scopes.enter_context(analyzer.constraint_scope(relation))
        for variable, value in values:
            # TVM raises without the override when a constraint `mod(s, k) == c` has recorded a residue for `s`.
            analyzer.bind(variable, value, allow_override=True)
    except BaseException:
        scopes.close()
        raise
    return Prepared(facts, analyzer, scopes, translator, z3)


@dataclasses.dataclass(slots=True)
class TimedAnswer:
    """One result with both timings in nanoseconds."""

    text: str
    call_ns: int = 0
    full_ns: int = 0
    reason: str = ""


def decided(prepared: Prepared, relation: tuple[str, Node, Node], strength: Any) -> TimedAnswer:
    """Try to prove the relation, then its negation. Full time excludes the translation between the calls."""
    times: list[int] = []
    for form, answer in ((relation, "True"), ((NEGATED[relation[0]], relation[1], relation[2]), "False")):
        claim = prepared.translator.relation(form)
        if isinstance(claim, bool):
            return TimedAnswer("True" if claim == (answer == "True") else "False")
        start = time.perf_counter_ns()
        holds = prepared.analyzer.can_prove(claim, strength)
        times.append(time.perf_counter_ns() - start)
        if holds:
            return TimedAnswer(answer, times[-1], sum(times))
    return TimedAnswer("Indeterminate", times[0], sum(times))


def proved(prepared: Prepared, relation: tuple[str, Node, Node]) -> TimedAnswer:
    """Decide the relation. With z3, retry an open proof on a fresh `Analyzer` and add its setup to the full time.

    z3's answers depend on the analyzer's earlier queries.
    """
    first = decided(prepared, relation, sym.ProofStrength.DEFAULT)
    if prepared.z3 is None or first.text != "Indeterminate":
        return first
    start = time.perf_counter_ns()
    fresh = prepare(prepared.facts, prepared.z3)
    setup = time.perf_counter_ns() - start
    with fresh.scopes:
        again = decided(fresh, relation, sym.ProofStrength.SYMBOLIC_BOUND)
    call_ns = first.call_ns if again.text == "Indeterminate" else again.call_ns
    return TimedAnswer(again.text, call_ns, first.full_ns + setup + again.full_ns)


def finite_bound(value: int) -> int | None:
    """Map TVM's infinity sentinels to None."""
    return None if abs(value) >= INT64_MAX else value


def tighter(
    first: tuple[int | None, int | None], second: tuple[int | None, int | None]
) -> tuple[int | None, int | None]:
    """The intersection of two ranges with None for an end without a bound."""
    lows = [low for low in (first[0], second[0]) if low is not None]
    highs = [high for high in (first[1], second[1]) if high is not None]
    return max(lows, default=None), min(highs, default=None)


def printed(value: Any) -> str:  # one branch per node
    """Use core syntax so `normalize` can parse the result."""
    if isinstance(value, T.IntImm):
        number = int(value.value)
        return f"({number})" if number < 0 else str(number)
    if isinstance(value, T.Var):
        return str(value.name)
    for node, operator in ((T.Add, " + "), (T.Sub, " - "), (T.Mul, "*")):
        if isinstance(value, node):
            return f"({printed(value.a)}{operator}{printed(value.b)})"
    for node, name in (
        (T.FloorDiv, "floordiv"),
        (T.FloorMod, "mod"),
        (T.Div, "truncdiv"),
        (T.Min, "min"),
        (T.Max, "max"),
    ):
        if isinstance(value, node):
            return f"{name}({printed(value.a)}, {printed(value.b)})"
    if isinstance(value, T.Mod):
        # Core syntax lacks a truncating remainder.
        a, b = printed(value.a), printed(value.b)
        return f"({a} - {b}*truncdiv({a}, {b}))"
    raise UnsupportedError(f"canonical form holds {type(value).__name__}")


def ask(prepared: Prepared, kind: str, text: str) -> TimedAnswer:
    """Time one call for the query kind and all calls needed to refine the answer."""
    parser = Parser()
    if kind == "prove":
        relation = parser.relation(text)
        if isinstance(relation, bool):
            return TimedAnswer(str(relation))
        return proved(prepared, relation)
    query = prepared.translator.expression(parser.expression(text))
    analyzer = prepared.analyzer
    start = time.perf_counter_ns()
    if kind == "canon":
        simplified = analyzer.simplify(query)
        call = time.perf_counter_ns() - start
        bounds = analyzer.const_int_bound(query)
    else:
        bounds = analyzer.const_int_bound(query)
        call = time.perf_counter_ns() - start
        simplified = analyzer.simplify(query)
    simplified_bounds = analyzer.const_int_bound(simplified)
    full = time.perf_counter_ns() - start
    low, high = tighter(
        (finite_bound(int(bounds.min_value)), finite_bound(int(bounds.max_value))),
        (finite_bound(int(simplified_bounds.min_value)), finite_bound(int(simplified_bounds.max_value))),
    )
    if kind == "sign":
        return TimedAnswer(sign_of(low, high), call, full)
    if kind == "range":
        return TimedAnswer(f"{'-inf' if low is None else low},{'inf' if high is None else high}", call, full)
    return TimedAnswer(str(low) if low is not None and low == high else printed(simplified), call, full)


def unanswered(error: Exception) -> TimedAnswer:
    """The failure marker and reason for an unanswered query."""
    if isinstance(error, UnparsedError):
        return TimedAnswer("!unparsed", reason="does not parse")
    if isinstance(error, UnsupportedError):
        return TimedAnswer("!unsupported", reason=str(error))
    return TimedAnswer("!unsupported", reason=f"TVM raises {type(error).__name__}")


def answer(prepared: Prepared, kind: str, text: str) -> TimedAnswer:
    """The timed answer to one query, or why it is unanswered."""
    try:
        return ask(prepared, kind, text)
    except Exception as error:  # noqa: BLE001  # a TVM error leaves the query unanswered; the summary counts it
        return unanswered(error)


# The queries of one fact list: each one's corpus index, kind and text, in file order.
Queries = list[tuple[int, str, str]]


def ordered_answers(facts: list[str], queries: Queries, z3: Limits | None) -> Iterator[int | None | TimedAnswer]:
    """Yield setup time in nanoseconds, then answers in file order.

    If setup fails, yield None and report the same failure for every query sharing the facts.
    """
    try:
        relations = parse_facts(Parser(), facts)
        start = time.perf_counter_ns()
        prepared = prepare(relations, z3)
        preparation = time.perf_counter_ns() - start
    except Exception as error:  # noqa: BLE001  # the summary counts the reason
        yield None
        yield from (unanswered(error) for _query in queries)
        return
    yield preparation
    # ExitStack closes scopes in reverse order. TVM aborts on any other order.
    with prepared.scopes:
        for _index, kind, text in queries:
            yield answer(prepared, kind, text)


def serve(connection: Connection, parent: Connection) -> None:
    """Give preparation and each query a separate deadline."""
    parent.close()
    # The default action kills the child even inside z3. A Python handler could wait until z3 returns.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    while True:
        facts, queries, z3 = connection.recv()
        signal.setitimer(signal.ITIMER_REAL, z3.deadline)
        for item in ordered_answers(facts, queries, z3):
            connection.send(item)
            signal.setitimer(signal.ITIMER_REAL, z3.deadline)
        signal.setitimer(signal.ITIMER_REAL, 0)


class Child:
    """Run `tvm-z3` in a child because z3 can run far past its resource limit.

    Reuse the child across fact lists because the first queries after a fork are slower.
    After a timeout or crash, start a new child for the remaining queries.
    """

    process: BaseProcess | None = None
    connection: Connection

    def start(self) -> BaseProcess:
        """Forks the process."""
        self.connection, other = FORK.Pipe()
        process = FORK.Process(target=serve, args=(other, self.connection), daemon=True)
        process.start()
        # Close the parent's copy so a child crash gives EOF instead of blocking recv().
        other.close()
        return process

    def one_pass(self, facts: list[str], queries: Queries, z3: Limits) -> tuple[int | None, list[TimedAnswer]]:
        """Return preparation time in nanoseconds and answers in query order."""
        preparation = None
        answers: list[TimedAnswer] = []
        while len(answers) < len(queries):
            if self.process is None:
                self.process = self.start()
            try:
                self.connection.send((facts, queries[len(answers) :], z3))
                preparation = self.connection.recv()
                while len(answers) < len(queries):
                    answers.append(self.connection.recv())
            except (EOFError, ConnectionError):
                self.process.join()
                timed_out = self.process.exitcode == -signal.SIGALRM
                self.process = None
                deadline = int(z3.deadline * 1e9)
                answers.append(
                    TimedAnswer("!timeout", deadline, deadline, reason="runs past the deadline")
                    if timed_out
                    else TimedAnswer("!unsupported", reason="TVM crashes")
                )
        return preparation, answers


CHILD = Child()


# A fact list, its queries, the passes, and the limits of `tvm-z3`.
Group = tuple[list[str], Queries, int, Limits | None]


def answer_group(group: Group) -> tuple[list[tuple[int, TimedAnswer]], Setup | None, int]:
    """Return indexed answers, shared setup and the number of answers that differ from the first pass.

    Each pass builds a fresh `Analyzer` for the group's facts. Minimize call, full and setup times independently.
    Add the fastest setup time to the first answered query's full time after all passes. A query that times out is not
    asked again.
    """
    facts, queries, repeat, z3 = group
    best: list[TimedAnswer] = []
    fastest_setup = None
    changed = 0
    for _ in range(repeat):
        asked = [position for position in range(len(queries)) if not best or best[position].text != "!timeout"]
        if z3:
            preparation, answers = CHILD.one_pass(facts, [queries[position] for position in asked], z3)
        else:
            preparation, *answers = cast("list[Any]", list(ordered_answers(facts, queries, None)))
        if preparation is not None:
            fastest_setup = preparation if fastest_setup is None else min(fastest_setup, preparation)
        if not best:
            best = answers
            continue
        for position, again in zip(asked, answers, strict=True):
            result = best[position]
            if again.text != result.text:
                changed += 1
                continue
            result.call_ns, result.full_ns = min(result.call_ns, again.call_ns), min(result.full_ns, again.full_ns)
    indexed = [(index, result) for (index, _kind, _text), result in zip(queries, best, strict=True)]
    setup = None
    if fastest_setup is not None:
        for index, result in indexed:
            if not result.text.startswith("!"):
                setup = Setup("prepare", index + 1, fastest_setup)
                result.full_ns += fastest_setup
                break
    return indexed, setup, changed


def parse_args() -> argparse.Namespace:
    """Check output paths and timing options before starting workers."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("answers", type=pathlib.Path)
    parser.add_argument("--z3", action="store_true", help="enable all extensions and retry open proofs with TVM's z3")
    parser.add_argument(
        "--z3-rlimit",
        type=int,
        default=Limits.rlimit,
        help="z3 resource limit per call (default %(default)s, as in TVM)",
    )
    parser.add_argument(
        "--z3-deadline", type=float, default=Limits.deadline, help="seconds per setup or query (default %(default)s)"
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="worker processes (default 1 because parallelism slows each query)"
    )
    parser.add_argument("--repeat", type=int, default=1, help="passes per fact list (default 1)")
    parser.add_argument(
        "--timing", choices=("call", "full"), default="call", help="record one call (default) or full time"
    )
    parser.add_argument("--full-answers", type=pathlib.Path, help="also write full timings from the same passes")
    args = parser.parse_args()
    if args.full_answers is not None:
        if args.timing == "full":
            parser.error("--full-answers requires call timing")
        if args.answers.resolve() == args.full_answers.resolve() or (
            args.answers.exists() and args.full_answers.exists() and args.answers.samefile(args.full_answers)
        ):
            parser.error("--full-answers requires a separate output file")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    return args


def main() -> None:
    """Answer the corpus given on the command line."""
    args = parse_args()
    queries = read_corpus(args.corpus)
    groups: dict[tuple[str, ...], list[tuple[int, str, str]]] = {}
    for index, (kind, text, facts) in enumerate(queries):
        groups.setdefault(tuple(facts), []).append((index, kind, text))
    z3 = Limits(args.z3_rlimit, args.z3_deadline) if args.z3 else None
    jobs = [(list(facts), group, args.repeat, z3) for facts, group in groups.items()]
    # ProcessPoolExecutor reports worker crashes. multiprocessing.Pool can hang if TVM kills a worker.
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(answer_group, jobs))
    answers = [TimedAnswer("") for _ in queries]
    setups: list[tuple[Setup, ...]] = [()] * len(queries)
    for group, setup, _changed in results:
        for index, result in group:
            answers[index] = result
            setups[index] = (setup,) if setup else ()

    def write(path: pathlib.Path, *, full: bool) -> int:
        rows = [
            Answer(kind, result.full_ns if full else result.call_ns, result.text, used if full else ())
            for (kind, _text, _facts), result, used in zip(queries, answers, setups, strict=True)
        ]
        z3_options = f" --z3 --z3-rlimit {args.z3_rlimit}" if args.z3 else ""
        header = f"musym_bench.tvm_answers{z3_options} --repeat {args.repeat}"
        write_answers(path, header + (" --timing full" if full else ""), rows)
        return sum(row.nanoseconds for row in rows)

    seconds = write(args.answers, full=args.timing == "full") * 1e-9
    if args.full_answers is not None:
        write(args.full_answers, full=True)
    reasons = Counter(result.reason for result in answers if result.reason)
    print(f"queries {len(answers)}, unanswered {sum(reasons.values())}, TVM {seconds:.3f} s")
    for reason, n in reasons.most_common():
        print(f"  {reason}: {n}")
    if changed := sum(changed for _group, _setup, changed in results):
        sys.exit(f"{changed} answers contradict an earlier pass")


if __name__ == "__main__":
    main()
