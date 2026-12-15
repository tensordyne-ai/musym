# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

from collections.abc import Iterable, Mapping, Sequence
import enum
import fractions
from typing import Never, overload



class SortErrorKind(enum.Enum):
    """Why a value could not be used as the requested symbolic sort."""

    RelationalInIntegerContext = 0

    ArithmeticInPredicateContext = 1

class EvaluationErrorKind(enum.Enum):
    """Why exact integer evaluation could not produce a value."""

    NotStatic = 0

    NotInteger = 1

    Undefined = 2

class Tribool:
    """Three-valued logic: true, false, or indeterminate (the default)."""

    @overload
    def __init__(self) -> None:
        """The indeterminate value."""

    @overload
    def __init__(self, value: bool) -> None:
        """The definite value `value`."""

    def is_true(self) -> bool:
        """Whether the value is true."""

    def is_false(self) -> bool:
        """Whether the value is false."""

    def is_indeterminate(self) -> bool:
        """Whether the value is neither true nor false."""

    def value(self) -> bool:
        """The definite value; raises RuntimeError when indeterminate."""

    def value_or(self, fallback: bool) -> bool:
        """The definite value, or `fallback` when indeterminate."""

    def __and__(self, arg: Tribool, /) -> Tribool: ...

    def __or__(self, arg: Tribool, /) -> Tribool: ...

    def __invert__(self) -> Tribool: ...

    def __eq__(self, arg: object, /) -> bool: ...

    def __hash__(self) -> int: ...

    def __bool__(self) -> Never: ...

    def __repr__(self) -> str: ...

    def __getstate__(self) -> str: ...

    def __setstate__(self, arg: str, /) -> None: ...

class SymPredicate:
    """A relation between integer expressions, or a Boolean constant."""

    @staticmethod
    def parse(text: str) -> SymPredicate:
        """
        Parse a relation or a Boolean constant. ValueError on any parse failure: invalid syntax, a non-integer literal, an unknown function, an integer outside [-(2**63 - 1), 2**63 - 1] or an expression deeper than the depth limit. SortError on an arithmetic root.
        """

    @staticmethod
    def always_true() -> SymPredicate:
        """The predicate that always holds."""

    @staticmethod
    def always_false() -> SymPredicate:
        """The predicate that never holds."""

    def free_symbols(self) -> set[str]:
        """The names of the symbols in the predicate."""

    def is_static(self) -> bool:
        """Whether the predicate contains no free symbols (syntactic)."""

    def relation(self) -> tuple[str, SymInt, SymInt] | None:
        """
        The operator and operands of the stored comparison, or None for a Boolean constant. A predicate is stored as one expression compared with 0, so the operator is `<=`, `==` or `!=` and the right operand is 0: `x < y` gives ('<=', x - y + 1, 0).
        """

    def __invert__(self) -> SymPredicate:
        """The negated relation."""

    def __eq__(self, arg: object, /) -> bool: ...

    def __ne__(self, arg: object, /) -> bool: ...

    def __hash__(self) -> int: ...

    def __bool__(self) -> Never: ...

    def __getstate__(self) -> str: ...

    def __setstate__(self, arg: str, /) -> None: ...

    @overload
    def prove(self, facts: QueryFacts, policy: ReasoningPolicy | None = None) -> Tribool:
        """
        Prove under an immutable snapshot, assuming every free symbol is integral.
        """

    @overload
    def prove(self, env: SymEnv, policy: ReasoningPolicy | None = None) -> Tribool:
        """Prove under the facts of the environment."""

    def substitute(self, mapping: Mapping[SymInt, SymInt | int]) -> SymPredicate:
        """
        Replace integer symbols with integer expressions. EvaluationError: Undefined when the result is undefined, such as a division by zero, and NotInteger when an exact division leaves a remainder. OverflowError when the result needs an integer outside [-(2**63 - 1), 2**63 - 1] or exceeds the expression depth limit.
        """

    def __str__(self) -> str: ...

    def __repr__(self) -> str: ...

class SymInt:
    """Integer-valued symbolic expression."""

    @overload
    def __init__(self) -> None:
        """Zero."""

    @overload
    def __init__(self, value: int) -> None:
        """
        An integer literal in [-(2**63 - 1), 2**63 - 1]; OverflowError beyond it. bool is rejected.
        """

    @staticmethod
    def symbol(name: str) -> SymInt:
        """A named integer-valued symbol."""

    @staticmethod
    def parse(text: str) -> SymInt:
        """
        Parse an arithmetic expression. ValueError on any parse failure: invalid syntax, a non-integer literal, an unknown function, an integer outside [-(2**63 - 1), 2**63 - 1] or an expression deeper than the depth limit. SortError on a relational root.
        """

    def free_symbols(self) -> set[str]:
        """The names of the symbols in the expression."""

    def is_static(self) -> bool:
        """
        Whether the expression contains no free symbols; syntactic, no reasoning.
        """

    def is_symbol(self) -> bool:
        """Whether the expression is a single symbol."""

    def is_integer_literal(self) -> bool:
        """Whether the expression is an integer literal; no reasoning."""

    def is_integer_valued(self) -> bool:
        """
        Whether the expression contains no exact division (div_exact), so it is defined wherever its divisors are nonzero; syntactic, no reasoning.
        """

    def evaluate_exact(self) -> int:
        """
        Evaluate a static integer expression exactly, or raise EvaluationError.
        """

    def __add__(self, other: SymInt | int, /) -> SymInt: ...

    def __radd__(self, other: int, /) -> SymInt: ...

    def __sub__(self, other: SymInt | int, /) -> SymInt: ...

    def __rsub__(self, other: int, /) -> SymInt: ...

    def __mul__(self, other: SymInt | int, /) -> SymInt: ...

    def __rmul__(self, other: int, /) -> SymInt: ...

    def __neg__(self) -> SymInt: ...

    def __abs__(self) -> SymInt: ...

    def __floordiv__(self, other: SymInt | int, /) -> SymInt: ...

    def __rfloordiv__(self, other: int, /) -> SymInt: ...

    def __mod__(self, other: SymInt | int, /) -> SymInt: ...

    def __rmod__(self, other: int, /) -> SymInt: ...

    def div_floor(self, other: SymInt | int) -> SymInt:
        """floor(self / other)."""

    def div_ceil(self, other: SymInt | int) -> SymInt:
        """ceiling(self / other)."""

    def div_exact(self, divisor: int) -> SymInt:
        """
        Return the exact quotient self / divisor. Raise EvaluationError for a zero divisor or a static dividend without a divisible integer value. Symbolic dividends require the caller to establish divisibility.
        """

    def affine_coefficients(self, symbol: SymInt) -> tuple[fractions.Fraction, fractions.Fraction] | None:
        """
        Return (slope, offset) for self = slope*symbol + offset with exact rational coefficients, or None. Extract coefficients without evaluating self.
        """

    def div_truncate(self, other: SymInt | int) -> SymInt:
        """self / other rounded toward zero."""

    def modulo(self, other: SymInt | int) -> SymInt:
        """
        Truncating remainder self - other * div_truncate(self, other); not to be mixed with modulo_size.
        """

    def modulo_size(self, other: SymInt | int) -> SymInt:
        """Floor remainder: self - other * (self // other). Same as `%`."""

    def min(self, other: SymInt | int) -> SymInt:
        """The smaller of self and other."""

    def max(self, other: SymInt | int) -> SymInt:
        """The larger of self and other."""

    def power(self, exponent: int) -> SymInt:
        """self raised to the non-negative integer `exponent`."""

    def round_up(self, other: SymInt | int) -> SymInt:
        """other * ceiling(self / other)."""

    def __lt__(self, other: SymInt | int, /) -> SymPredicate: ...

    def __le__(self, other: SymInt | int, /) -> SymPredicate: ...

    def __gt__(self, other: SymInt | int, /) -> SymPredicate: ...

    def __ge__(self, other: SymInt | int, /) -> SymPredicate: ...

    def equals(self, other: SymInt | int) -> SymPredicate:
        """The symbolic predicate self == other."""

    def not_equals(self, other: SymInt | int) -> SymPredicate:
        """The symbolic predicate self != other."""

    def __eq__(self, arg: object, /) -> bool: ...

    def __ne__(self, arg: object, /) -> bool: ...

    def __hash__(self) -> int: ...

    def __bool__(self) -> Never: ...

    def __getstate__(self) -> str: ...

    def __setstate__(self, arg: str, /) -> None: ...

    @overload
    def simplify(self, facts: QueryFacts, policy: ReasoningPolicy | None = None) -> SymInt:
        """
        Canonicalize under an immutable snapshot, assuming every free symbol is integral.
        """

    @overload
    def simplify(self, env: SymEnv, policy: ReasoningPolicy | None = None) -> SymInt:
        """Canonicalize under the facts of the environment."""

    @overload
    def equivalent_to(self, other: SymInt | int, facts: QueryFacts, policy: ReasoningPolicy | None = None) -> Tribool:
        """
        Whether self == other under an immutable snapshot, assuming every free symbol is integral.
        """

    @overload
    def equivalent_to(self, other: SymInt | int, env: SymEnv, policy: ReasoningPolicy | None = None) -> Tribool:
        """Whether self == other under the facts of the environment."""

    def substitute(self, mapping: Mapping[SymInt, SymInt | int]) -> SymInt:
        """
        Replace integer symbols with integer expressions. EvaluationError: Undefined when the result is undefined, such as a division by zero, and NotInteger when an exact division leaves a remainder. OverflowError when the result needs an integer outside [-(2**63 - 1), 2**63 - 1] or exceeds the expression depth limit.
        """

    def __str__(self) -> str: ...

    def __repr__(self) -> str: ...

class ReasoningEffort(enum.Enum):
    """The reasoning methods a query may use."""

    Low = 0
    """
    Bounds over intervals, linear facts, congruences and one-step combination.
    """

    Medium = 1
    """Also Fourier-Motzkin projection and case splits."""

    High = 2
    """
    Also exact ISL reasoning on what the core leaves undecided; the built-in default.
    """

class ReasoningPolicy:
    """Immutable options that affect reasoning and cache identity."""

    def __init__(self, effort: ReasoningEffort) -> None:
        """The policy that reasons at `effort`."""

    @property
    def effort(self) -> ReasoningEffort:
        """The reasoning effort."""

    def __eq__(self, arg: object, /) -> bool: ...

    def __hash__(self) -> int: ...

    def __repr__(self) -> str: ...

    def __getstate__(self) -> ReasoningEffort: ...

    def __setstate__(self, arg: ReasoningEffort, /) -> None: ...

class reasoning_policy:
    """
    Inside the with block, calls on this thread that omit a policy use `policy`. Blocks nest. Entering a block fixes the process default effort. Exit on the thread that entered the block. Exiting also ends the blocks entered later on that thread. You can reuse the context manager after its with statement exits. Re-entering it before then raises RuntimeError, even on another thread.
    """

    def __init__(self, policy: ReasoningPolicy) -> None:
        """A block that sets `policy` while it is active."""

    def __enter__(self) -> ReasoningPolicy: ...

    def __exit__(self, exc_type: object | None, exc_value: object | None, traceback: object | None) -> None: ...

def clear_reasoning_caches() -> None:
    """
    Empty the process-wide reasoning caches: the answer tables, the prepared reasoners and the scope snapshots. Interned expressions and fact sets stay.
    """

def current_reasoning_policy() -> ReasoningPolicy:
    """
    The policy inherited by calls that omit one; reading it fixes the process default effort.
    """

def select_default_reasoning_effort(effort: ReasoningEffort) -> None:
    """
    Select the process default effort before anything reads it; a later different selection raises RuntimeError.
    """

class QueryFacts:
    """
    Immutable snapshot. Its canonical predicates determine equality and hashing.
    """

    def __init__(self) -> None:
        """The snapshot with no predicates."""

    @staticmethod
    def from_predicates(predicates: Iterable[SymPredicate]) -> QueryFacts:
        """The snapshot of the given predicates."""

    def predicates(self) -> list[SymPredicate]:
        """The canonical, deduplicated predicates."""

    def __eq__(self, arg: object, /) -> bool: ...

    def __hash__(self) -> int: ...

    def __getstate__(self) -> list[SymPredicate]: ...

    def __setstate__(self, arg: Sequence[SymPredicate], /) -> None: ...

    def __repr__(self) -> str: ...

class SymEnv:
    """Mutable store of predicates indexed by free symbol."""

    def __init__(self) -> None:
        """An environment with no facts."""

    def add_predicate(self, predicate: SymPredicate) -> None:
        """
        Register a predicate idempotently. The constant true is ignored. ValueError for a predicate without a free symbol that is false or undefined.
        """

    def clear(self) -> None:
        """Remove all facts."""

    def snapshot(self, symbols: Iterable[str]) -> QueryFacts:
        """
        An immutable snapshot of predicates connected to `symbols` by chains of shared free symbols.

        Later changes to the environment do not affect it.
        """

def range_of(expr: SymInt, facts: QueryFacts, policy: ReasoningPolicy | None = None) -> tuple[int | None, int | None]:
    """
    A conservative range (lower, upper) of `expr` under `facts`; a side is None where no finite bound is proved.
    """
