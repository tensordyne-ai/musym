# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Answers a corpus with PyTorch's dynamic-shape reasoning, the SymPy-based `ShapeEnv`.

usage: python -m musym_bench.torch_answers CORPUS ANSWERS [--jobs N] [--repeat N] [--timing call|full]
                                              [--full-answers FILE]

Write the results in the answer-file format described in bench/TOOLS.md. Each distinct fact list gets its own
`ShapeEnv` with one unbacked symbol per musym symbol. Queries sharing those facts run in file order and reuse that
environment's caches. Facts are encoded as follows.
- if an equality contains a symbol with unit coefficient, substitute for the first such symbol in name order;
- every other fact is a deferred runtime assert (`guard_or_defer_runtime_assert`, the path of `torch._check`). The
  value ranges are then refined from every assert again until they stop changing, for at most one round more than
  there are symbols: enough for a chain of inequalities between them.

`floor` and `ceiling` of a quotient become `FloorDiv(a, b)` and `-FloorDiv(-a, b)`, `mod` becomes `PythonMod`, and `min`
and `max` become torch's own `Min` and `Max`. It answers:
- prove: True or False when `_maybe_evaluate_static`, the decision behind `statically_known_true`, folds the relation;
- range: the bounds of `bound_sympy`, rounded inward to integers;
- sign: the sign of that range;
- canon: `simplify`, or the literal when `bound_sympy` of that form has one value.

A query is `!unsupported` when it truncates a non-integer quotient (`simplify` rewrites `TruncToInt(IntTrueDiv)` to
`FloorDiv`), divides by a literal zero, has facts that fold to false, has a canonical form with a function the answer
syntax lacks, or makes torch raise. It is `!unparsed` when its text or a fact's does not parse. The summary counts each
reason.

Use `--full-answers FILE` to write full times alongside call times from the same passes.
With `--timing call`, the default, each query's time covers the one call that answers it: `_maybe_evaluate_static`,
`bound_sympy` or `simplify`. Call time excludes building the `ShapeEnv` with the facts and the `bound_sympy` that folds
a canonical form to a literal. With `--timing full`, the time also covers that `bound_sympy`,
and the first answered query of each fact list pays for substituting the equalities and building the `ShapeEnv` with
the facts. Parsing, translating the query and printing the answer are never timed. `--repeat` passes each build a fresh
`ShapeEnv` per fact list, and each query keeps its fastest time. SymPy's caches persist from one query to the next and
from one pass to the next within a worker, which lowers the times of later passes. `--jobs` workers answer fact lists in
parallel; the default, one, keeps parallel workers from slowing down each query's time.
"""

# ruff: noqa: T201  # a command-line tool that prints a summary

import argparse
import dataclasses
import logging
import pathlib
import re
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, cast

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import sympy as sp  # noqa: E402  # after the warning filter: torch warns at import without NumPy
from torch.fx.experimental.symbolic_shapes import ShapeEnv  # noqa: E402
from torch.utils._sympy import functions as tf  # noqa: E402

from musym_bench.answers import Answer, Setup, sign_of, write_answers  # noqa: E402
from musym_bench.corpus import read_corpus, tokenize  # noqa: E402

NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
RELATIONS = {"==": sp.Eq, "!=": sp.Ne, "<=": sp.Le, ">=": sp.Ge, "<": sp.Lt, ">": sp.Gt}


class UnparsedError(Exception):
    """A text outside musym's printed syntax and the core's."""


class UnsupportedError(Exception):
    """A query that `ShapeEnv` cannot express soundly, or a form the answer syntax cannot print."""


def expr(value: object) -> sp.Expr:
    """`value` as the SymPy expression it is: SymPy types the arguments and results of its operations as `Basic`."""
    return cast("sp.Expr", value)


def quotient(value: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """The numerator and denominator of `value` over a common denominator."""
    return sp.fraction(sp.together(value))


def floor_of(value: sp.Expr) -> sp.Expr:
    """`floor(value)` as a `FloorDiv` of its numerator and denominator."""
    numerator, denominator = quotient(value)
    return numerator if denominator == 1 else expr(tf.FloorDiv(numerator, denominator))


def ceiling_of(value: sp.Expr) -> sp.Expr:
    """`ceiling(value)` as `-FloorDiv(-a, b)`, exact for either sign of `b`; torch's `CeilDiv` assumes `b > 0`."""
    numerator, denominator = quotient(value)
    return numerator if denominator == 1 else -expr(tf.FloorDiv(-numerator, denominator))


def truncate_of(value: sp.Expr) -> sp.Expr:
    """`truncate(value)` of an integer `value`; `ShapeEnv` cannot express a truncating division soundly."""
    numerator, denominator = quotient(value)
    if denominator != 1:
        raise UnsupportedError("truncating division of a non-integer")
    return numerator


# Each function of musym's syntax and the core's: its arity (None for any) and its torch SymPy form.
FUNCTIONS = {
    "floor": (1, floor_of),
    "ceiling": (1, ceiling_of),
    "truncate": (1, truncate_of),
    "abs": (1, sp.Abs),
    "Abs": (1, sp.Abs),
    "mod": (2, tf.PythonMod),
    "Mod": (2, tf.PythonMod),
    "floordiv": (2, lambda a, b: floor_of(a / b)),
    "ceildiv": (2, lambda a, b: ceiling_of(a / b)),
    "truncdiv": (2, lambda a, b: truncate_of(a / b)),
    "exactdiv": (2, lambda a, b: a / b),
    "min": (None, tf.Min),
    "Min": (None, tf.Min),
    "max": (None, tf.Max),
    "Max": (None, tf.Max),
}


class Parser:
    """Reads musym's printed syntax and the core's into torch's SymPy over integer symbols."""

    def relation(self, text: str) -> sp.Basic:
        """A relation, or true or false."""
        if text in ("True", "False"):
            return sp.true if text == "True" else sp.false
        self.start(text)
        left = self.sum()
        operator = self.next()
        if operator not in RELATIONS:
            raise UnparsedError(text)
        result = RELATIONS[operator](left, self.sum())
        self.end(text)
        return result

    def expression(self, text: str) -> sp.Expr:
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
        """The next token."""
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def expect(self, token: str) -> None:
        """Consumes `token`, or fails."""
        if self.next() != token:
            raise UnparsedError(token)

    def end(self, text: str) -> None:
        """Fails unless every token was read."""
        if self.position != len(self.tokens):
            raise UnparsedError(text)

    def sum(self) -> sp.Expr:
        """A sum of terms."""
        result = self.term()
        while self.peek() in ("+", "-"):
            plus = self.next() == "+"
            right = self.term()
            result = result + right if plus else result - right
        return result

    def term(self) -> sp.Expr:
        """A product or exact quotient of powers."""
        result = self.power()
        while self.peek() in ("*", "/"):
            multiply = self.next() == "*"
            right = self.power()
            if not multiply and right.is_zero:
                raise UnsupportedError("division by zero")
            result = result * right if multiply else result / right
        return result

    def power(self) -> sp.Expr:
        """A power with an integer exponent, after any signs."""
        if self.peek() in ("+", "-"):
            return self.power() if self.next() == "+" else -self.power()
        base = self.atom()
        if self.peek() != "**":
            return base
        self.next()
        exponent = self.power()
        if not exponent.is_Integer:
            raise UnparsedError("non-integer exponent")
        return base**exponent

    def atom(self) -> sp.Expr:
        """A literal, a symbol, a parenthesized sum or a call."""
        token = self.next()
        if token.isdigit():
            return sp.Integer(int(token))
        if token == "(":  # noqa: S105  # a token, not a password
            result = self.sum()
            self.expect(")")
            return result
        if not NAME.fullmatch(token):
            raise UnparsedError(token)
        if self.peek() != "(":
            return sp.Symbol(token, integer=True)
        self.next()
        arguments = [self.sum()]
        while self.peek() == ",":
            self.next()
            arguments.append(self.sum())
        self.expect(")")
        arity, build = FUNCTIONS.get(token, (0, None))
        if build is None or arity not in (None, len(arguments)):
            raise UnparsedError(token)
        return build(*arguments)  # ty: ignore[invalid-explicit-return]


def solve(equality: sp.Eq, substitutions: dict[sp.Symbol, sp.Expr]) -> tuple[sp.Symbol, sp.Expr] | None:
    """The first symbol by name with a unit coefficient in `equality` after `substitutions`, and its value, or None."""
    difference = sp.expand(sp.expand(expr(equality.lhs) - expr(equality.rhs)).xreplace(substitutions))
    for symbol in sorted(difference.free_symbols, key=lambda s: s.name):
        coefficient = difference.coeff(symbol)
        others = difference - coefficient * symbol
        if coefficient in (1, -1) and symbol not in others.free_symbols:
            return symbol, sp.expand(-others / coefficient)
    return None


def substitute_equalities(facts: list[sp.Basic]) -> tuple[dict[sp.Symbol, sp.Expr], list[sp.Basic]]:
    """The substitution of each equality with a unit-coefficient symbol, and the other facts after it."""
    substitutions: dict[sp.Symbol, sp.Expr] = {}
    rest = []
    for fact in facts:
        solved = solve(fact, substitutions) if isinstance(fact, sp.Eq) else None
        if solved is None:
            rest.append(fact)
            continue
        symbol, value = solved
        substitutions = {s: v.xreplace({symbol: value}) for s, v in substitutions.items()}
        substitutions[symbol] = value
    return substitutions, [fact.xreplace(substitutions) for fact in rest]


def parse_facts(parser: Parser, facts: list[str]) -> list[sp.Basic]:
    """The relations among `facts`; a domain fact adds nothing, since every symbol is an integer."""
    relations = []
    for fact in facts:
        if not fact.startswith("Contains("):
            relations.append(parser.relation(fact))
        elif not fact.endswith(", Integers)"):
            raise UnsupportedError("a domain other than the integers")
    return relations


def refine(env: ShapeEnv, asserts: list[sp.Basic], rounds: int) -> None:
    """Refines the value ranges from every assert until they stop changing, for at most `rounds` rounds.

    `ShapeEnv` refines once per assert. A cycle of asserts that the facts contradict can raise a lower bound forever.
    """
    for _ in range(rounds):
        before = dict(env.var_to_range)
        for assertion in asserts:
            env._refine_ranges(cast("sp.logic.boolalg.Boolean", assertion))
        if env.var_to_range == before:
            return


@dataclasses.dataclass
class Prepared:
    """A `ShapeEnv` holding one fact list, the substitution of its equalities, and each symbol's unbacked symbol."""

    env: ShapeEnv
    substitutions: dict[sp.Symbol, sp.Expr]
    unbacked: dict[sp.Symbol, sp.Symbol]

    def query(self, kind: str, text: str) -> tuple[sp.Basic, dict[sp.Symbol, str]]:
        """The query over unbacked symbols, and each unbacked symbol's name; a symbol the facts lack gets one now."""
        parser = Parser()
        query = (parser.relation(text) if kind == "prove" else parser.expression(text)).xreplace(self.substitutions)
        for symbol in sorted(cast("set[sp.Symbol]", query.free_symbols - self.unbacked.keys()), key=lambda s: s.name):
            self.unbacked[symbol] = cast("sp.Symbol", self.env.create_unbacked_symint().node.expr)
        return query.xreplace(self.unbacked), {u: symbol.name for symbol, u in self.unbacked.items()}


def prepare(facts: list[sp.Basic]) -> Prepared:
    """A fresh `ShapeEnv` holding the parsed `facts`, with one unbacked symbol per symbol of the facts."""
    substitutions, relations = substitute_equalities(facts)
    env = ShapeEnv()
    symbols = sorted(cast("set[sp.Symbol]", set().union(*(r.free_symbols for r in relations))), key=lambda s: s.name)
    unbacked = {symbol: cast("sp.Symbol", env.create_unbacked_symint().node.expr) for symbol in symbols}
    asserts = []
    for relation in relations:
        assertion = relation.xreplace(unbacked)
        if assertion is sp.false:
            raise UnsupportedError("facts fold to false")
        if assertion is not sp.true:
            # False when the earlier facts contradict the assertion; it is then not recorded.
            if not env.guard_or_defer_runtime_assert(assertion, "fact"):
                raise UnsupportedError("facts fold to false")
            asserts.append(assertion)
    # One round per symbol relaxes a chain of inequalities between them, and one more confirms that nothing changes.
    refine(env, asserts, len(symbols) + 1)
    return Prepared(env, substitutions, unbacked)


def ask(env: ShapeEnv, kind: str, query: sp.Basic) -> Any:
    """`ShapeEnv`'s result for one query, from one call: a decision, a value range or a canonical form."""
    if kind == "prove":
        return env._maybe_evaluate_static(query)
    if kind in ("range", "sign"):
        return env.bound_sympy(expr(query))
    return env.simplify(query)


def folded(env: ShapeEnv, form: sp.Basic) -> sp.Basic:
    """The literal of a canonical form whose `bound_sympy` has one value, else the form."""
    if form.free_symbols:
        bounds = env.bound_sympy(expr(form))
        if bounds.lower == bounds.upper and isinstance(bounds.lower, sp.Integer):
            return bounds.lower
    return form


def end(value: sp.Expr, *, lower: bool) -> int | None:
    """An end of a value range rounded inward to an integer, or None when it is not a finite rational."""
    if not isinstance(value, sp.Rational):
        return None
    return -(-value.p // value.q) if lower else value.p // value.q


# Each function of torch's SymPy and the core's name for it.
CALLS: dict[type, str] = {
    tf.FloorDiv: "floordiv",
    tf.CleanDiv: "floordiv",
    tf.PythonMod: "mod",
    tf.Max: "max",
    tf.Min: "min",
    sp.Max: "max",
    sp.Min: "min",
    sp.Abs: "abs",
    sp.floor: "floor",
    tf.FloorToInt: "floor",
    sp.ceiling: "ceiling",
    tf.CeilToInt: "ceiling",
    tf.TruncToInt: "truncate",
}


class Printer:
    """Prints torch's SymPy in the core's syntax, naming each unbacked symbol as `names` does."""

    def __init__(self, names: dict[sp.Symbol, str]) -> None:
        self.names = names

    def form(self, value: sp.Basic) -> str:
        """`value` in the core's syntax."""
        if value.is_Integer:
            return str(value)
        if value.is_Rational:
            rational = cast("sp.Rational", value)
            return f"{rational.p}/{rational.q}"
        if value.is_Symbol:
            if value not in self.names:
                raise UnsupportedError(f"canonical form holds the symbol {value}")
            return self.names[cast("sp.Symbol", value)]
        if value.is_Add:
            text = self.form(value.args[0])
            for term in map(self.form, value.args[1:]):
                text += f" - {term[1:]}" if term.startswith("-") else f" + {term}"
            return text
        if value.is_Mul:
            return "*".join(self.form(a) if a.is_Integer else self.wrapped(a) for a in value.args)
        return self.call(value)

    def call(self, value: sp.Basic) -> str:
        """A power, an exact quotient or a function of `value` in the core's syntax."""
        if isinstance(value, sp.Pow | tf.PowByNatural):
            base, exponent = value.args
            if not exponent.is_Integer:
                raise UnsupportedError("canonical form holds a non-integer exponent")
            return f"{self.wrapped(base)}**{exponent}" if expr(exponent) >= 0 else f"{self.wrapped(base)}**({exponent})"
        if isinstance(value, tf.IntTrueDiv):
            return f"{self.wrapped(value.args[0])}/{self.wrapped(value.args[1])}"
        if isinstance(value, tf.Identity):
            return self.form(value.args[0])
        if type(value) not in CALLS:
            raise UnsupportedError(f"canonical form holds {type(value).__name__}")
        return f"{CALLS[type(value)]}({', '.join(map(self.form, value.args))})"

    def wrapped(self, value: sp.Basic) -> str:
        """`value` in the core's syntax, in parentheses unless it is a symbol, a natural number or a call."""
        text = self.form(value)
        atomic = value.is_Symbol or (value.is_Integer and expr(value) >= 0) or type(value) in CALLS
        return text if atomic else f"({text})"


def render(kind: str, result: Any, names: dict[sp.Symbol, str]) -> str:
    """The answer text of `ShapeEnv`'s result for one query."""
    if kind == "prove":
        return {sp.true: "True", sp.false: "False"}.get(result, "Indeterminate")
    if kind == "canon":
        return Printer(names).form(result)
    low, high = end(result.lower, lower=True), end(result.upper, lower=False)
    if kind == "sign":
        return sign_of(low, high)
    return f"{'-inf' if low is None else low},{'inf' if high is None else high}"


@dataclasses.dataclass(slots=True)
class TimedAnswer:
    """One result with both timings in nanoseconds."""

    text: str
    call_ns: int = 0
    full_ns: int = 0
    reason: str = ""


def unanswered(error: Exception) -> TimedAnswer:
    """The failure marker and reason for an unanswered query."""
    if isinstance(error, UnparsedError):
        return TimedAnswer("!unparsed", reason="does not parse")
    if isinstance(error, UnsupportedError):
        return TimedAnswer("!unsupported", reason=str(error))
    return TimedAnswer("!unsupported", reason=f"torch raises {type(error).__name__}")


def answer(prepared: Prepared, kind: str, text: str) -> TimedAnswer:
    """Time `ask` once. Full timing also includes folding a canonical form."""
    try:
        query, names = prepared.query(kind, text)
        start = time.perf_counter_ns()
        result = ask(prepared.env, kind, query)
        call_ns = full_ns = time.perf_counter_ns() - start
        if kind == "canon":
            result = folded(prepared.env, result)
            full_ns = time.perf_counter_ns() - start
        return TimedAnswer(render(kind, result, names), call_ns, full_ns)
    except Exception as error:  # noqa: BLE001  # a torch error leaves the query unanswered; the summary counts it
        return unanswered(error)


# Shared facts, queries in file order (corpus index, kind, text) and pass count.
Group = tuple[list[str], list[tuple[int, str, str]], int]


def answer_group(group: Group) -> tuple[list[tuple[int, TimedAnswer]], Setup | None, int]:
    """Each query's corpus index and answer, the setup they share, and how many answers a later pass changed.

    Each pass builds a fresh `ShapeEnv` for the group's facts. Minimize call, full and setup times independently.
    Add the fastest setup time to the first answered query's full time after all passes.
    """
    facts, queries, repeat = group
    best: list[TimedAnswer] = []
    fastest_setup = None
    changed = 0
    for _ in range(repeat):
        try:
            relations = parse_facts(Parser(), facts)
            start = time.perf_counter_ns()
            prepared = prepare(relations)
            preparation = time.perf_counter_ns() - start
        except Exception as error:  # noqa: BLE001  # facts torch cannot hold leave every query of the group unanswered
            return [(index, unanswered(error)) for index, _kind, _text in queries], None, 0
        fastest_setup = preparation if fastest_setup is None else min(fastest_setup, preparation)
        answers = [answer(prepared, kind, text) for _index, kind, text in queries]
        if not best:
            best = answers
            continue
        for first, again in zip(best, answers, strict=True):
            changed += first.text != again.text
            first.call_ns = min(first.call_ns, again.call_ns)
            first.full_ns = min(first.full_ns, again.full_ns)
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
    parser.add_argument("--jobs", type=int, default=1, help="worker processes; more slow down each query's time")
    parser.add_argument("--repeat", type=int, default=1, help="passes; each query keeps its fastest time")
    parser.add_argument("--timing", choices=("call", "full"), default="call", help="what each query's time covers")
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
    jobs = [(list(facts), group, args.repeat) for facts, group in groups.items()]
    # multiprocessing.Pool can hang if a PyTorch worker crashes. ProcessPoolExecutor reports the failure.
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
        header = f"musym_bench.torch_answers --repeat {args.repeat}" + (" --timing full" if full else "")
        write_answers(path, header, rows)
        return sum(row.nanoseconds for row in rows)

    seconds = write(args.answers, full=args.timing == "full") * 1e-9
    if args.full_answers is not None:
        write(args.full_answers, full=True)
    reasons = Counter(result.reason for result in answers if result.reason)
    print(f"queries {len(answers)}, unanswered {sum(reasons.values())}, torch {seconds:.3f} s")
    for reason, n in reasons.most_common():
        print(f"  {reason}: {n}")
    if changed := sum(changed for _group, _setup, changed in results):
        sys.exit(f"{changed} answers differ between passes")


if __name__ == "__main__":
    main()
