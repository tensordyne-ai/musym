# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Uses z3 to check stronger answers, conflicting answers and different canonical forms.

Select claims by comparing normalized answers, then check the original printed answers. See “Referee” in
bench/TOOLS.md for the selection rules, encodings and verdicts.
"""

# ruff: noqa: T201  # prints the verdicts of a command-line tool

import functools
import hashlib
import json
import multiprocessing
import operator
import os
import pathlib
import re
import select
import signal
import traceback
from collections import Counter
from collections.abc import Callable
from typing import NamedTuple, cast

import z3

from musym_bench.answers import UNANSWERED, Answer, classify, range_ends, read_answers
from musym_bench.corpus import Query, read_corpus, tokenize

COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
}
# A claim to check: kind, query, facts and answer.
Job = tuple[str, str, list[str], str]
# Wall-clock seconds after which a claim is killed: z3 does not count all of its work against the resource limit.
DEADLINE = 60


def arith(value: object) -> z3.ArithRef:
    """`value` as the arithmetic term it is: z3 types its results as any expression."""
    return cast("z3.ArithRef", value)


def formula(value: object) -> z3.BoolRef:
    """`value` as the formula it is: z3 types its results as any expression."""
    return cast("z3.BoolRef", value)


def real(value: z3.ArithRef) -> z3.ArithRef:
    """`value` as a real term."""
    return arith(z3.ToReal(value)) if value.is_int() else value


def literal(value: z3.ArithRef) -> int | None:
    """The value of an integer literal, else None."""
    return value.as_long() if isinstance(value, z3.IntNumRef) else None


def is_stronger(name: str) -> bool:
    """Whether a class selects the other answer for a stronger claim or a different canonical form."""
    stronger = ("only other decides", "only other folds", ": tighter", "unanswered by baseline")
    return name.endswith(stronger) or name.startswith("canon form: differs")


def checks_both(name: str) -> bool:
    """Whether a class says that each answer claims what the other does not: a conflict or a mixed range."""
    return "CONFLICT" in name or "DISJOINT" in name or "tighter at one end" in name


class UnsupportedError(Exception):
    """A text the referee does not read."""


class Fraction(NamedTuple):
    """An integer numerator over a nonzero integer denominator, None for 1. A real term has no denominator."""

    numerator: z3.ArithRef
    denominator: z3.ArithRef | None = None


class Encoder:
    """Parses both printed syntaxes into z3 terms and collects their definedness conditions.

    Each encoder owns a fresh z3 context. Symbols are integers and rationals are exact. By default a quotient stays a
    `Fraction`, and rounding it uses z3's integer division and remainder. `real_terms` divides real terms instead and
    rounds with `ToInt`. See bench/TOOLS.md, Referee, for why verdicts use both encodings.
    """

    def __init__(self, *, real_terms: bool = False) -> None:
        self.context = z3.Context()
        self.real_terms = real_terms
        self.symbols: dict[str, Fraction] = {}
        self.defined: list[z3.BoolRef] = []

    def integer(self, value: int) -> Fraction:
        """An integer literal in the sort of this encoding."""
        term = z3.IntVal(value, self.context)
        return Fraction(real(term) if self.real_terms else term)

    def relation(self, text: str) -> z3.BoolRef:
        """A relation, or True or False."""
        if text in ("True", "False"):
            return z3.BoolVal(text == "True", self.context)
        self.tokens, self.position = self.tokenize(text), 0
        left = self.sum()
        operator = self.next()
        if operator not in COMPARISONS:
            raise UnsupportedError(text)
        result = self.compare(operator, left, self.sum())
        self.end(text)
        return result

    def expression(self, text: str) -> tuple[z3.ArithRef, z3.BoolRef]:
        """The value of an arithmetic expression rounded down, and whether the expression is an integer."""
        self.tokens, self.position = self.tokenize(text), 0
        result = self.sum()
        self.end(text)
        return self.floor(result).numerator, self.is_integer(result)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """The tokens of `text`."""
        tokens = tokenize(text)
        if tokens is None:
            raise UnsupportedError(text)
        return tokens

    def next(self) -> str:
        """Consumes the next token."""
        token = self.peek()
        self.position += 1
        return token

    def peek(self) -> str:
        """The next token."""
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def end(self, text: str) -> None:
        """Fails unless every token was read."""
        if self.position != len(self.tokens):
            raise UnsupportedError(text)

    def sum(self) -> Fraction:
        """A sum of terms."""
        result = self.negate(self.term()) if self.peek() == "-" and self.next() else self.term()
        while self.peek() in ("+", "-"):
            combine = self.add if self.next() == "+" else self.subtract
            result = combine(result, self.term())
        return result

    def term(self) -> Fraction:
        """A product or quotient of powers."""
        result = self.power()
        while self.peek() in ("*", "/"):
            multiply = self.next() == "*"
            result = self.multiply(result, self.power()) if multiply else self.divide(result, self.power())
        return result

    def power(self) -> Fraction:
        """A power with an integer exponent, or a negated power."""
        if self.peek() == "-":
            self.next()
            return self.negate(self.power())
        base = self.atom()
        if self.peek() != "**":
            return base
        self.next()
        # SymEngine prints a negative exponent in parentheses: `x**(-1)`.
        parenthesized = self.peek() == "(" and bool(self.next())
        negative = self.peek() == "-" and bool(self.next())
        exponent = self.next()
        if not exponent.isdigit() or (parenthesized and self.next() != ")"):
            raise UnsupportedError(exponent)
        result = self.integer(1)
        for _ in range(int(exponent)):
            result = self.multiply(result, base)
        return self.divide(self.integer(1), result) if negative else result

    def atom(self) -> Fraction:
        """A literal, a symbol, a parenthesized sum or a call."""
        token = self.next()
        if token.isdigit():
            return self.integer(int(token))
        if token == "(":  # noqa: S105  # a token, not a password
            result = self.sum()
            if self.next() != ")":
                raise UnsupportedError(token)
            return result
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", token):
            raise UnsupportedError(token)
        if self.peek() != "(":
            symbol = z3.Int(token, self.context)
            return self.symbols.setdefault(token, Fraction(real(symbol) if self.real_terms else symbol))
        self.next()
        arguments = [self.sum()]
        while self.peek() == ",":
            self.next()
            arguments.append(self.sum())
        if self.next() != ")":
            raise UnsupportedError(token)
        return self.call(token, arguments)

    @staticmethod
    def negate(a: Fraction) -> Fraction:
        """`-a`."""
        value = literal(a.numerator)
        return Fraction(arith(-a.numerator) if value is None else z3.IntVal(-value, a.numerator.ctx), a.denominator)

    @staticmethod
    def times(a: z3.ArithRef, b: z3.ArithRef | None) -> z3.ArithRef:
        """`a*b`, folding literals so that a product of literal denominators stays a literal."""
        x, y = literal(a), 1 if b is None else literal(b)
        if b is None or y == 1:
            return a
        if x is not None and y is not None:
            return z3.IntVal(x * y, a.ctx)
        return b if x == 1 else arith(a * b)

    def fraction(self, numerator: z3.ArithRef, denominator: z3.ArithRef | None) -> Fraction:
        """`numerator / denominator` with a positive literal denominator, or None for the literal 1."""
        value = None if denominator is None else literal(denominator)
        if value is not None and value < 0:
            return self.fraction(self.negate(Fraction(numerator)).numerator, z3.IntVal(-value, self.context))
        return Fraction(numerator, None if value == 1 else denominator)

    def common(self, a: Fraction, b: Fraction) -> tuple[z3.ArithRef, z3.ArithRef, z3.ArithRef | None]:
        """The numerators of `a` and `b` over a common denominator, and that denominator."""
        if a.denominator is None and b.denominator is None:
            return a.numerator, b.numerator, None
        if a.denominator is not None and b.denominator is not None and a.denominator.eq(b.denominator):
            return a.numerator, b.numerator, a.denominator
        left, right = self.times(a.numerator, b.denominator), self.times(b.numerator, a.denominator)
        return left, right, self.multiply(a, b).denominator

    def add(self, a: Fraction, b: Fraction) -> Fraction:
        """`a + b`."""
        left, right, denominator = self.common(a, b)
        return Fraction(arith(left + right), denominator)

    def subtract(self, a: Fraction, b: Fraction) -> Fraction:
        """`a - b`, which z3 can decide faster than `a + (-b)`."""
        left, right, denominator = self.common(a, b)
        return Fraction(arith(left - right), denominator)

    def choose(self, condition: z3.BoolRef, a: Fraction, b: Fraction) -> Fraction:
        """`a` where `condition` holds, else `b`."""
        left, right, denominator = self.common(a, b)
        return Fraction(arith(z3.If(condition, left, right)), denominator)

    def multiply(self, a: Fraction, b: Fraction) -> Fraction:
        """`a*b`."""
        denominator = b.denominator if a.denominator is None else self.times(a.denominator, b.denominator)
        return self.fraction(self.times(a.numerator, b.numerator), denominator)

    def divide(self, a: Fraction, b: Fraction) -> Fraction:
        """The exact `a / b`, defined where `b` is nonzero."""
        self.defined.append(formula(b.numerator != 0))
        if self.real_terms:
            return Fraction(arith(a.numerator / b.numerator))
        denominator = b.numerator if a.denominator is None else self.times(a.denominator, b.numerator)
        return self.fraction(self.times(a.numerator, b.denominator), denominator)

    def compare(self, operator: str, a: Fraction, b: Fraction) -> z3.BoolRef:
        """`a OP b`. A positive literal denominator can be cleared; with a symbolic one, both sides become real."""
        left, right, denominator = self.common(a, b)
        if denominator is not None and literal(denominator) is None:
            left, right = (arith(real(n) if d is None else real(n) / real(d)) for n, d in (a, b))
        return COMPARISONS[operator](left, right)

    def is_integer(self, a: Fraction) -> z3.BoolRef:
        """Whether `a` is an integer."""
        if self.real_terms:
            return formula(z3.IsInt(a.numerator))
        if a.denominator is None:
            return z3.BoolVal(True, self.context)
        return formula(a.numerator % a.denominator == 0)

    def floor(self, a: Fraction) -> Fraction:
        """`a` rounded down. z3's integer division rounds down for a positive divisor only."""
        if self.real_terms:
            return Fraction(real(arith(z3.ToInt(a.numerator))))
        n, d = a
        if d is None:
            return a
        if literal(d) is not None:
            return Fraction(arith(n / d))
        return Fraction(arith(z3.If(d > 0, n / d, (-n) / (-d))))

    def ceiling(self, a: Fraction) -> Fraction:
        """`a` rounded up."""
        return self.negate(self.floor(self.negate(a)))

    def truncate(self, a: Fraction) -> Fraction:
        """`a` rounded toward zero."""
        return self.choose(self.compare(">=", a, self.integer(0)), self.floor(a), self.ceiling(a))

    def call(self, name: str, arguments: list[Fraction]) -> Fraction:  # noqa: C901, PLR0911  # one case per function
        """A function of musym's syntax or the core's."""
        unary = {"floor": self.floor, "ceiling": self.ceiling, "truncate": self.truncate}
        if name in unary and len(arguments) == 1:
            return unary[name](arguments[0])
        if name == "abs" and len(arguments) == 1:
            a = arguments[0]
            return self.choose(self.compare(">=", a, self.integer(0)), a, self.negate(a))
        if name in ("min", "max") and arguments:
            result = arguments[0]
            for argument in arguments[1:]:
                result = self.choose(self.compare("<" if name == "min" else ">", argument, result), argument, result)
            return result
        if len(arguments) != 2:
            raise UnsupportedError(name)
        a, b = arguments
        if name in ("mod", "floordiv", "ceildiv", "truncdiv", "exactdiv"):
            quotient = self.divide(a, b)
            if name == "mod":
                return self.subtract(a, self.multiply(b, self.floor(quotient)))
            if name == "floordiv":
                return self.floor(quotient)
            if name == "ceildiv":
                return self.ceiling(quotient)
            if name == "truncdiv":
                return self.truncate(quotient)
            self.defined.append(self.is_integer(quotient))
            return self.floor(quotient)
        raise UnsupportedError(name)


def claims(encoder: Encoder, kind: str, value: z3.ArithRef | z3.BoolRef, answer: str) -> z3.BoolRef:
    """Encodes the answer's claim about `value`, including the answer's definedness conditions.

    `value` is a formula for a `prove` query and an integer-valued term otherwise.
    """
    if kind == "prove":
        if answer not in ("True", "False"):
            raise UnsupportedError(answer)
        return formula(value) if answer == "True" else formula(z3.Not(value))
    if kind == "canon":
        before = len(encoder.defined)
        form, is_integer = encoder.expression(answer)
        return formula(z3.And(*encoder.defined[before:], is_integer, value == form))
    try:
        low, high = range_ends(answer)
    except ValueError as error:
        raise UnsupportedError(answer) from error
    bounds = [z3.BoolVal(True, encoder.context)]
    if low is not None:
        bounds.append(arith(value) >= low)
    if high is not None:
        bounds.append(arith(value) <= high)
    return formula(z3.And(*bounds))


def claims_nothing(kind: str, answer: str) -> bool:
    """Whether `answer` is absent or leaves the proof, sign or range unconstrained."""
    if answer in UNANSWERED:
        return True
    if kind == "prove":
        return answer == "Indeterminate"
    if kind == "canon":
        return False
    try:
        return range_ends(answer) == (None, None)
    except ValueError:
        return False


def encoded_verdict(encoder: Encoder, job: Job, rlimit: int) -> str:
    """valid, invalid, unknown or unsupported for one claim in the encoding of `encoder`."""
    kind, query, facts, answer = job
    try:
        hypotheses = [encoder.relation(f) for f in facts if not f.startswith("Contains(")]
        # musym's expressions are integer-valued: a range holds the integers the value takes.
        question, is_integer = (encoder.relation(query), True) if kind == "prove" else encoder.expression(query)
        defined_before = len(encoder.defined)
        claim = claims(encoder, kind, question, answer)
    except UnsupportedError:
        return "unsupported"
    solver = z3.Solver(ctx=encoder.context)
    solver.set("rlimit", rlimit)
    # The query's own definedness is a hypothesis; the answer's is part of the claim.
    solver.add(*hypotheses, *encoder.defined[:defined_before], is_integer, z3.Not(claim))
    result = solver.check()
    if result == z3.unsat:
        return "valid"
    if result == z3.sat:
        # z3 can return a model that does not satisfy the negated claim; only a model that does is a refutation.
        model = solver.model()
        refuted = model.eval(z3.And(*solver.assertions()), model_completion=True)
        return "invalid" if z3.is_true(refuted) else "unknown"
    return "unknown"


def verdict(job: Job, rlimit: int) -> str:
    """Returns a claim's verdict, with a separate z3 resource limit `rlimit` for each encoding.

    A claim that z3 leaves undecided over integer terms is asked again over real terms.
    """
    if claims_nothing(job[0], job[3]):
        return "nothing claimed"
    result = encoded_verdict(Encoder(), job, rlimit)
    return encoded_verdict(Encoder(real_terms=True), job, rlimit) if result == "unknown" else result


def within(deadline: float, compute: Callable[[], str]) -> str | None:
    """The result of `compute` from a forked child process, or None if the child still runs after `deadline` s.

    z3 does not count all of its work against its resource limit, so only killing its process bounds its time. A child
    that exits without a result prints its traceback and makes this raise `RuntimeError`. A result is at most 4096
    bytes.
    """
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_end)
        status = 1
        try:
            os.write(write_end, compute().encode())
            status = 0
        except BaseException:  # noqa: BLE001  # the forked child exits here, never returning into the pool worker
            traceback.print_exc()
        finally:
            os._exit(status)
    os.close(write_end)
    ready, _, _ = select.select([read_end], [], [], deadline)
    if not ready:
        os.kill(child, signal.SIGKILL)
    result = os.read(read_end, 4096).decode() if ready else None
    os.waitpid(child, 0)
    os.close(read_end)
    if result == "":
        raise RuntimeError("the child process exited without a result")
    return result


def verdict_within(job: Job, rlimit: int, deadline: float) -> str:
    """The verdict of one claim from a forked child process, or `timed out` if the child still runs after `deadline` s.

    A child that exits without a verdict prints its traceback and makes this raise `RuntimeError`.
    """
    try:
        return within(deadline, lambda: verdict(job, rlimit)) or "timed out"
    except RuntimeError as error:
        raise RuntimeError(f"the referee exited without a verdict on {job[0]} {job[1]}") from error


def printed(path: pathlib.Path, answers: list[Answer]) -> list[str]:
    """The answers as the answerer printed them: from the `.answers` file next to a `.normalized` one, if any."""
    raw = path.with_suffix(".answers")
    if path.suffix == ".normalized" and raw.exists():
        return [answer.text for answer in read_answers(raw)]
    return [answer.text for answer in answers]


def selected(
    queries: list[Query],
    answers: tuple[list[Answer], list[Answer]],
    printed_answers: tuple[list[str], list[str]],
    every: int,
) -> tuple[list[tuple[int, str]], list[Job]]:
    """The claims to check, as (line, label) and as jobs, from the (baseline, other) answers.

    `answers` are the normalized answers, which decide what is checked; `printed_answers` are the texts checked.
    """
    (baseline, other), (raw_baseline, raw_other) = answers, printed_answers
    jobs, labels = [], []
    for index, ((kind, text, fact_list), base, answer) in enumerate(zip(queries, baseline, other, strict=True)):
        classes = classify(base, answer)
        both = [name for name in classes if checks_both(name)]
        label = both[0] if both else classes[-1]
        stronger = any(is_stronger(name) for name in classes) and not claims_nothing(kind, raw_other[index])
        if both or stronger:
            labels.append((index + 1, "other: " + label))
            jobs.append((kind, text, fact_list, raw_other[index]))
        elif every and index % every == 0:
            labels.append((index + 1, "other, sampled: " + label))
            jobs.append((kind, text, fact_list, raw_other[index]))
        if both:
            labels.append((index + 1, "baseline: " + label))
            jobs.append((kind, text, fact_list, raw_baseline[index]))
    return labels, jobs


def check(
    corpus: pathlib.Path, files: tuple[pathlib.Path, pathlib.Path], every: int, rlimit: int, jobs: int
) -> tuple[list[tuple[int, str]], list[Job], list[str]]:
    """Checks the selected claims of the (baseline, other) normalized answer files of `corpus` in `jobs` processes.

    Returns the (line, label) and the job of each claim, and its verdict.
    """
    baseline, other = files
    baseline_answers, other_answers = read_answers(baseline), read_answers(other)
    raw = (printed(baseline, baseline_answers), printed(other, other_answers))
    labels, claims_to_check = selected(read_corpus(corpus), (baseline_answers, other_answers), raw, every)
    check_one = functools.partial(verdict_within, rlimit=rlimit, deadline=DEADLINE)
    # Schedule claims separately because their durations vary widely and hard claims cluster on nearby lines.
    with multiprocessing.Pool(jobs) as pool:
        verdicts = pool.map(check_one, claims_to_check, chunksize=1)
    return labels, claims_to_check, verdicts


def write_jsonl(
    path: pathlib.Path,
    corpus: pathlib.Path,
    files: tuple[pathlib.Path, pathlib.Path],
    checked: tuple[list[tuple[int, str]], list[Job], list[str]],
    rlimit: int,
) -> None:
    """Writes one JSON object per checked claim of `check` to `path`; the file names give the corpus and answerers."""
    corpus_sha256 = hashlib.sha256(corpus.read_bytes()).hexdigest()
    answerers = [path.stem.removeprefix(corpus.stem + ".") for path in files]
    with path.open("w") as output:
        for (line, label), job, result in zip(*checked, strict=True):
            record = {
                "corpus": corpus.stem,
                "corpus_sha256": corpus_sha256,
                "answerer": answerers[0 if label.startswith("baseline:") else 1],
                "line": line,
                "kind": job[0],
                "answer": job[3],
                "verdict": result,
                "rlimit": rlimit,
                "comparison": label,
            }
            output.write(json.dumps(record) + "\n")


def print_verdicts(labels: list[tuple[int, str]], verdicts: list[str]) -> None:
    """Prints the verdict counts per class, then each invalid claim."""
    counts = Counter((label, result) for (_line, label), result in zip(labels, verdicts, strict=True))
    for (label, result), n in sorted(counts.items()):
        print(f"{label:<64} {result:<16} {n:>7}")
    for (line, label), result in zip(labels, verdicts, strict=True):
        if result == "invalid":
            print(f"INVALID line {line}: {label}")
