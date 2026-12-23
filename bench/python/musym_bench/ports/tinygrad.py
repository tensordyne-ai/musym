# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates tinygrad's symbolic tests into the corpus `tinygrad-tests` and their answers.

See bench/CORPORA.md, tinygrad-tests.

The translator parses each test file with `ast` and evaluates the statements of each test method over a model of
tinygrad's `UOp`; it never imports or runs tinygrad. A modelled `UOp` is an integer expression of the corpus syntax
with the domains of its variables, a relation between two such expressions, or a conjunction of relations. Run
`cases` only on a checkout whose files `base.write_port` has checked against their pinned SHA-256s: the evaluator runs
the loops and arithmetic of the test text, so a hostile file can make it loop or allocate.

The evaluator models an explicit set of Python constructs and refuses the others:
- Statements: assignments to names and to tuples of names, `+=` and the like on a name, an annotated assignment, an
  expression, `for` over a tuple or a list without `else`, `with self.subTest(...)` and `with Context(...)` without
  `as`, `with self.assertRaises(...)` (its body does not run), `try` with only `except AssertionError:` handlers, `if`
  on a Python value, `assert`, a nested `def` or `lambda` with positional parameters, `return`, `import`, `pass`.
- Expressions: literals, names, attributes, calls, arithmetic, comparisons, `and`/`or` and `x if c else y` on Python
  values, tuples, lists, f-strings, subscripts of a tuple or a list, `:=`, a list comprehension with one `for` over a
  tuple or a list.
A statement outside this set, a loop or an `if` over a `UOp` or an unknown value, an unpacking of the wrong length, or a
call that does not fit a function's parameters makes the enclosing test one case skipped as `unsupported construct`,
with the construct as the detail. An expression outside the set is a value the model does not have, and a claim on it
is skipped under its reason.

A case is one assertion site of a test:
- `helper_test_variable(v, vmin, vmax, rendered)`: `range v` with `vmin,vmax`, and the simplification of `v` to the
  rendered form. When `v` is a relation and the rendered form is `True` or `False`, the case is `prove v` with that
  answer.
- A simplification: `check_uop_against_string(self, u, rendered)`, `assertEqual(u.simplify(), w)`,
  `assertEqual(u.ssimplify(), w)`, `assertIs(graph_rewrite(u, ...), w)`, `assertIs(u.simplify().arg, w)`,
  `assertEqual(u.render(), rendered)` or `assertIn(u.render(), (rendered,))`. The queries are those of
  `base.simplification`: `prove u == w` and `canon u`, or none when the two texts are equal.
- A bound: `assertEqual(u.vmin, a)` with `assertEqual(u.vmax, b)` (the two sites are one case),
  `assertEqual((u.vmin, u.vmax), (a, b))`, `assertEqual(u._min_max, (a, b))` or `assert u.vmin == a and u.vmax == b`:
  `range u` with `a,b`. A lone `vmin` or `vmax` leaves `inf` or `-inf` at the other end. A relation bounded
  `False,False` or `True,True` gives `prove u` with `False` or `True`.
- An index check of test_simplify_valid_idx.py, `check(load, sidx, svalid)` or `check(load, svalid, sidx0, sidx1)`: a
  simplification of each index under the facts of the load's gate, and one case for the claim about the gate.
- Any other `self.assert*` call or `assert` statement is a case skipped as `other assertion`, and a call of another
  method of the test class one skipped as `other helper`; the detail names the method. A test method without any of
  these sites is one case skipped as `no claim`.
For claims inside a test-defined function, record the line where the test called the function.

Facts: the domain of each variable in the order the claim first uses it, then, for an index check, each relation of the
gate. `Variable("a", 0, 8)` gives `0 <= a` and `a <= 8`. `UOp.range(n, 0)` is the variable `r0` with `0 <= r0` and
`r0 <= n - 1` for a literal `n`, or `r0 < n` for an expression; `UOp.special(n, "gidx0")` is `gidx0` in the same way.

Semantics, checked in tinygrad at 5db89dc:
- A `Variable` without a dtype is a `dtypes.weakint` (`UOp.variable`, tinygrad/uop/ops.py). `weakint` is an 800-bit
  signed integer type (`DTypes.weakint`, `DType.min`, `DType.max` in tinygrad/dtype.py). `wrapped` wraps the bounds of
  unsigned types only and `fits` checks the signed fixed-width types only (tinygrad/uop/ops.py,
  tinygrad/uop/symbolic.py), so the values in these tests are not wrapped. A variable or a constant of another dtype is
  skipped (`fixed-width dtype`, `float`, `boolean value`).
- `a // b` is `Ops.DIV` (`ElementwiseMixin.div`, tinygrad/mixin/elementwise.py), floor division for every sign:
  `floordiv` in `python_alu` (tinygrad/helpers.py) and `z3_floordiv` (tinygrad/uop/validate.py). It becomes
  `floordiv(a, b)`.
- `a % b` is `Ops.MOD` (`ElementwiseMixin.mod`), the remainder of floor division, with the sign of `b`: `floormod`
  and `a - z3_floordiv(a, b)*b`. It becomes `mod(a, b)`.
- Division by zero: `python_alu` gives 0 for `a // 0` and `a` for `a % 0`, and simplifying a literal zero divisor
  raises `ZeroDivisionError` (`test_div_mod_zero`). musym leaves a zero divisor undefined, so a case is skipped
  when interval arithmetic over the variable domains does not exclude zero from a divisor (`divisor may be zero`).
- `a.maximum(b)` is `Ops.MAX`: `max(a, b)`. `a.minimum(b)` is `~max(~a, ~b)` at `weakint`: `min(a, b)`. tinygrad
  builds `-a` as `a*(-1)`; the corpus text keeps `-a`. `+`, `-` and `*` are the same.
- `<`, `>`, `<=`, `>=`, `!=`, `.ne` and `.eq` build relations; `.logical_not()`, `.eq(False)` and `.ne(True)` negate
  one. `&` of relations is their conjunction. Python's `==` on two `UOp`s is identity, not a relation.
- Python's `bool()` of a `UOp` simplifies it and raises unless its bounds decide it (`UOp.__bool__`, `UOp._eval`), so
  the builtins `max` and `min` of `UOp`s compare through tinygrad's simplifier; the model skips them (`python builtin`).
- `vmin` and `vmax` (`UOp._min_max`) are interval arithmetic over the variable domains: a sound range that need not be
  tight (`TestSymbolicNumeric`: "the min and max may not be exact"). `helper_test_variable` takes them of the
  simplified expression, which it proves equal to `v` with z3 unless `test_z3=False`.
- `check_uop_against_string` evaluates the rendered text with Python's `eval` over the variables and compares the
  `UOp`s after reordering commutative operands, so a rendered text is a Python expression; `max` in it is Python's
  builtin. `u.render()` is compared as text: there `max(a, b)` is the renderer's spelling of `Ops.MAX`
  (tinygrad/uop/render.py). `assertIn(u.render(), (s,))` accepts any text of a tuple; a tuple of several is skipped.

Skipped cases, by reason:
- `bit operation`, `boolean operation`, `boolean value`, `cast`, `where`, `float`, `fixed-width dtype`, `vector`,
  `invalid`, `python builtin`: the claim uses an operation or a type the corpus syntax does not state with tinygrad's
  semantics.
- `other operation`: a function or method the model does not have, such as `gcd`, `divide_exact`, `bind` or
  `substitute` (the detail names it).
- `boolean result`: a relation that simplifies to another relation; no query states that two relations are equivalent.
- `undecided relation`: a relation bounded `False,True`, which claims nothing.
- `gate claim`: the simplified gate of an index check, or a dropped gate.
- `divisor may be zero`; `empty domain`: a variable whose domain has no value; `name clash`: two variables of one name
  with different domains; `reserved name`; `symbolic bound`: a `Variable` bounded by an expression.
- `expected failure`, `skipped test`: a test under `unittest.expectedFailure` or `unittest.skip`.
- `alternative expectations`: a claim in a `try` whose `except AssertionError` accepts another answer.
- `unchanged`: a simplification whose expected form prints as the expression (`base.UNCHANGED`).
- `alternative renderings`: `assertIn` of a rendered text in a tuple of several texts.
- `other assertion`, `other helper`, `no claim`, `unsupported construct`: as above.
"""

import ast
import dataclasses
import functools
import operator
import pathlib
from collections.abc import Callable, Iterable, Sequence
from typing import Any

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

SYMBOLIC_FILE = "test/null/test_uop_symbolic.py"
VMIN_VMAX_FILE = "test/null/test_uop_vmin_vmax.py"
VALID_FILE = "test/null/test_simplify_valid_idx.py"
TEST_FILES = (SYMBOLIC_FILE, VMIN_VMAX_FILE, VALID_FILE)
PROVENANCE = Provenance(
    project="tinygrad",
    repository="https://github.com/tinygrad/tinygrad",
    commit="5db89dca1e08012bcc6da699fe86898e24ee8027",
    files={
        SYMBOLIC_FILE: "47c59a7ef2d8cb8a1026072045cb4f2beb7d4f70d347da9ea0187c0233c6a6f0",
        VMIN_VMAX_FILE: "b20d135e895cee803bcbda4163b4fa5ba9cfcc31765bc14455fd2fac0ef4f2a7",
        VALID_FILE: "c9c1c340ed58783b74fea9f5005ce94669a83775325758da769b8925a064cf72",
        "LICENSE": "00146150f1082f320d608ba481acc3fbfacf8a9914354c2c96b6f44719d5e977",
    },
    spdx="MIT",
    copyright="Copyright (c) 2024, the tiny corp",
    licenses=("LICENSE",),
)

BIT_OPERATION = "bit operation"
BOOLEAN_OPERATION = "boolean operation"
BOOLEAN_VALUE = "boolean value"
CAST = "cast"
WHERE = "where"
FLOAT = "float"
FIXED_WIDTH = "fixed-width dtype"
VECTOR = "vector"
INVALID = "invalid"
PYTHON_BUILTIN = "python builtin"
OTHER_OPERATION = "other operation"
BOOLEAN_RESULT = "boolean result"
UNDECIDED = "undecided relation"
GATE_CLAIM = "gate claim"
DIVISOR_ZERO = "divisor may be zero"
EMPTY_DOMAIN = "empty domain"
NAME_CLASH = "name clash"
RESERVED_NAME = "reserved name"
SYMBOLIC_BOUND = "symbolic bound"
EXPECTED_FAILURE = "expected failure"
SKIPPED_TEST = "skipped test"
ALTERNATIVES = "alternative expectations"
RENDERINGS = "alternative renderings"
OTHER_ASSERTION = "other assertion"
OTHER_HELPER = "other helper"
NO_CLAIM = "no claim"
UNSUPPORTED_CONSTRUCT = "unsupported construct"

WEAKINT = "weakint"
FLOAT_DTYPES = {"half", "bfloat16", "double", "weakfloat", "default_float"}
NEGATIONS = {"<": ">=", ">=": "<", ">": "<=", "<=": ">", "==": "!=", "!=": "=="}
COMPARISONS: dict[type[ast.cmpop], str] = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=", ast.NotEq: "!="}
ARITHMETIC: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
}
PYTHON_BINARY: dict[type[ast.operator], Callable[[Any, Any], object]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.Div: operator.truediv,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
PYTHON_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], object]] = {
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
# The largest exponent of `**` and shift of `<<` the evaluator computes on Python numbers, and the longest `range`.
LARGEST_EXPONENT = 256
LONGEST_RANGE = 100_000
# The members of `Ops` that `UOp.alu` builds with an operator of the corpus syntax.
ALU = {"ADD": "+", "SUB": "-", "MUL": "*", "DIV": "floordiv", "MOD": "mod", "MAX": "max"}
# The keyword arguments each claim method of a test class takes besides its positional ones.
CLAIM_KEYWORDS = {
    "helper_test_variable": {"test_z3"},
    "assertEqual": {"msg"},
    "assertIs": {"msg"},
    "assertIn": {"msg"},
    "check": {"extra"},
}
# The contexts whose body runs as written: they neither catch an exception nor bind a name.
PLAIN_CONTEXTS = {"subTest", "Context"}


class SkipError(Exception):
    """A claim that the corpus cannot state; its arguments are the reason and a detail."""


class RefusedError(Exception):
    """A Python construct the evaluator does not model; the enclosing test is one `unsupported construct` case."""


@dataclasses.dataclass(frozen=True)
class Variable:
    """A variable of the model: its name, its domain as facts, and literal bounds of that domain."""

    name: str
    facts: tuple[str, ...]
    low: int
    high: int


@dataclasses.dataclass(frozen=True)
class Relation:
    """`left operator right`, with an operator of the corpus syntax."""

    operator: str
    left: Expr
    right: Expr

    def text(self) -> str:
        """The relation in the corpus syntax."""
        return f"{text(self.left)} {self.operator} {text(self.right)}"

    def negated(self) -> "Relation":
        """The relation that holds where this one does not."""
        return Relation(NEGATIONS[self.operator], self.left, self.right)


@dataclasses.dataclass(frozen=True)
class Conjunction:
    """Relations joined with `&`."""

    relations: tuple[Relation, ...]


type Node = Expr | Relation | Conjunction


@dataclasses.dataclass(frozen=True)
class Sym:
    """A `UOp` of the model: an integer expression, a relation or a conjunction, and the variables it uses."""

    node: Node
    variables: tuple[Variable, ...] = ()

    @property
    def boolean(self) -> bool:
        """Whether the `UOp` is a relation or a conjunction."""
        return isinstance(self.node, Relation | Conjunction)

    @property
    def expression(self) -> Expr:
        """The integer expression; a PortError for a relation."""
        if isinstance(self.node, Relation | Conjunction):
            raise PortError(f"{self.node} is not an integer expression")
        return self.node


@dataclasses.dataclass(frozen=True)
class Unsupported:
    """An unsupported value with a skip reason and details for any claim that uses it."""

    reason: str
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class Bound:
    """`u.vmin` or `u.vmax`."""

    subject: object
    end: str


@dataclasses.dataclass(frozen=True)
class Bounds:
    """`u._min_max`."""

    subject: object


@dataclasses.dataclass(frozen=True)
class Simplified:
    """`u.simplify()`, `u.ssimplify()` or `graph_rewrite(u, ...)`: `u`, which a claim compares with its answer."""

    subject: object


@dataclasses.dataclass(frozen=True)
class Rendered:
    """`u.render()`, which renders `u` simplified."""

    subject: object


@dataclasses.dataclass(frozen=True)
class GatedLoad:
    """A load whose index, or image coordinates (x, y), a gate guards (test_simplify_valid_idx.py)."""

    gate: object
    indices: tuple[object, ...]


@dataclasses.dataclass(frozen=True)
class Opaque:
    """A module, class, or pattern matcher that the model identifies by name alone."""

    name: str


@dataclasses.dataclass(frozen=True)
class DType:
    """A tinygrad dtype, by its name in `dtypes`."""

    name: str


@dataclasses.dataclass(frozen=True)
class OpName:
    """A member of tinygrad's `Ops`."""

    name: str


@dataclasses.dataclass(frozen=True)
class Builtin:
    """A Python builtin, or a function that the model gives meaning to by its name."""

    name: str


@dataclasses.dataclass(frozen=True)
class Method:
    """An attribute of a value, to be called."""

    receiver: object
    name: str


@dataclasses.dataclass(frozen=True)
class SelfRef:
    """`self` in a method of a test class."""


@dataclasses.dataclass(frozen=True)
class Refused:
    """A function of the test file that the evaluator refuses to call: the construct it uses."""

    construct: str


class Scope:
    """Names bound in a module or a function body, with the enclosing scope."""

    def __init__(self, parent: "Scope | None" = None, names: dict[str, object] | None = None) -> None:
        self.parent = parent
        self.names = names if names is not None else {}

    def lookup(self, name: str) -> object:
        """The value bound to `name` here or in an enclosing scope; an Opaque value for a name bound nowhere."""
        scope: Scope | None = self
        while scope is not None:
            if name in scope.names:
                return scope.names[name]
            scope = scope.parent
        return Opaque(name)


@dataclasses.dataclass(eq=False)
class Closure:
    """A function or a lambda of a test file and the scope it was defined in."""

    parameters: tuple[str, ...]
    defaults: tuple[object, ...]
    body: list[ast.stmt] | ast.expr
    scope: Scope


@dataclasses.dataclass(frozen=True)
class Returned:
    """The value of a `return` statement."""

    value: object


def items(value: object) -> list[object]:
    """The items of a tuple or a list."""
    return list(value) if isinstance(value, tuple | list) else []


def is_python(value: object) -> bool:
    """Whether `value` is a plain Python value: a number, a string, None, or a tuple or list of them."""
    if isinstance(value, tuple | list):
        return all(is_python(item) for item in items(value))
    return value is None or isinstance(value, int | float | str)


def first_unsupported(*values: object) -> Unsupported | None:
    """The first value that is Unsupported."""
    return next((value for value in values if isinstance(value, Unsupported)), None)


def describe(value: object) -> str:
    """A short name of a value the model cannot use."""
    if isinstance(value, Opaque | Builtin | DType | OpName | Method):
        return value.name
    if isinstance(value, Unsupported):
        return value.detail or value.reason
    return type(value).__name__


def merged(*syms: Sym) -> tuple[Variable, ...] | Unsupported:
    """List variables in order of first use. Return Unsupported if a name refers to two different domains."""
    seen: dict[str, Variable] = {}
    for sym in syms:
        for variable in sym.variables:
            if seen.setdefault(variable.name, variable) != variable:
                return Unsupported(NAME_CLASH, variable.name)
    return tuple(seen.values())


def as_sym(value: object) -> Sym | Unsupported:
    """`value` as an operand of a `UOp` operation: a Python int is a constant."""
    if isinstance(value, Simplified):
        value = value.subject
    if isinstance(value, Sym | Unsupported):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Sym(value)
    reasons: list[tuple[type, str]] = [(bool, BOOLEAN_VALUE), (float, FLOAT), (tuple, VECTOR)]
    reason = next((reason for kind, reason in reasons if isinstance(value, kind)), OTHER_OPERATION)
    return Unsupported(reason, describe(value) if reason == OTHER_OPERATION else "")


def integers(*values: object) -> list[Sym] | Unsupported:
    """`values` as integer `UOp`s: Unsupported for a relation or a conjunction."""
    syms = [as_sym(value) for value in values]
    if unsupported := first_unsupported(*syms):
        return unsupported
    checked = [sym for sym in syms if isinstance(sym, Sym)]
    return Unsupported(BOOLEAN_VALUE) if any(sym.boolean for sym in checked) else checked


def combine(name: str, *operands: object) -> Sym | Unsupported:
    """The integer operation `name` of `operands`."""
    syms = integers(*operands)
    if isinstance(syms, Unsupported):
        return syms
    variables = merged(*syms)
    if isinstance(variables, Unsupported):
        return variables
    return Sym(Op(name, tuple(sym.expression for sym in syms)), variables)


def relation(name: str, left: object, right: object) -> Sym | Unsupported:
    """The relation `left name right` of two integer `UOp`s."""
    syms = integers(left, right)
    if isinstance(syms, Unsupported):
        return syms
    variables = merged(*syms)
    if isinstance(variables, Unsupported):
        return variables
    return Sym(Relation(name, syms[0].expression, syms[1].expression), variables)


def boolean(value: object) -> bool | None:
    """A Python bool, or the int 0 or 1, as a bool; None for anything else."""
    if isinstance(value, bool):
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    return None


def equality(sym: Sym, negate: bool, other: object) -> Sym | Unsupported:
    """`sym.eq(other)` (negate False) or `sym.ne(other)` (negate True)."""
    if not sym.boolean:
        return relation("!=" if negate else "==", sym, other)
    value = boolean(other)
    if value is None or not isinstance(sym.node, Relation):
        return Unsupported(BOOLEAN_OPERATION)
    return Sym(sym.node.negated(), sym.variables) if value == negate else sym


def logical_not(value: object) -> Sym | Unsupported:
    """`value.logical_not()`: the negated relation."""
    if isinstance(value, Unsupported):
        return value
    if isinstance(value, Sym) and isinstance(value.node, Relation):
        return Sym(value.node.negated(), value.variables)
    return Unsupported(BOOLEAN_OPERATION if isinstance(value, Sym) and value.boolean else BOOLEAN_VALUE)


def conjunction(left: object, right: object) -> Sym | Unsupported:
    """`left & right` of two relations or conjunctions; Unsupported for integers, a bit operation."""
    syms = [as_sym(left), as_sym(right)]
    if unsupported := first_unsupported(*syms):
        return unsupported
    checked = [sym for sym in syms if isinstance(sym, Sym)]
    relations: list[Relation] = []
    for sym in checked:
        if isinstance(sym.node, Relation):
            relations.append(sym.node)
        elif isinstance(sym.node, Conjunction):
            relations += sym.node.relations
        else:
            return Unsupported(BIT_OPERATION)
    variables = merged(*checked)
    return variables if isinstance(variables, Unsupported) else Sym(Conjunction(tuple(relations)), variables)


def bitwise(node: ast.operator, left: object, right: object) -> Sym | Unsupported:
    """`&`, `|`, `^`, `<<` or `>>` with a `UOp` operand."""
    if isinstance(node, ast.BitAnd):
        return conjunction(left, right)
    syms = [as_sym(left), as_sym(right)]
    if unsupported := first_unsupported(*syms):
        return unsupported
    boolean_operand = any(isinstance(sym, Sym) and sym.boolean for sym in syms)
    return Unsupported(BOOLEAN_OPERATION if boolean_operand else BIT_OPERATION)


def python_binary(node: ast.operator, left: float, right: float) -> object:
    """`left node right` of two Python numbers; Unsupported where Python raises or the result could be huge."""
    huge = isinstance(node, ast.Pow | ast.LShift) and abs(right) > LARGEST_EXPONENT
    if huge or type(node) not in PYTHON_BINARY:
        return Unsupported(OTHER_OPERATION, type(node).__name__)
    try:
        return PYTHON_BINARY[type(node)](left, right)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        return Unsupported(OTHER_OPERATION, str(error))


def binary(node: ast.operator, left: object, right: object) -> object:
    """`left node right` of Python numbers or `UOp`s."""
    if unsupported := first_unsupported(left, right):
        return unsupported
    if isinstance(left, int | float) and isinstance(right, int | float):
        return python_binary(node, left, right)
    if type(node) in ARITHMETIC:
        return combine(ARITHMETIC[type(node)], left, right)
    if isinstance(node, ast.Div):
        return Unsupported(FLOAT)
    return bitwise(node, left, right)


def negative(value: object) -> object:
    """`-value`: a Python number, `-u` for an integer `UOp`, the negated relation for a boolean one."""
    if isinstance(value, int | float):
        return -value
    sym = as_sym(value)
    if isinstance(sym, Unsupported):
        return sym
    if sym.boolean:
        return logical_not(sym)
    return Sym(Op("neg", (sym.expression,)), sym.variables)


def unary(node: ast.unaryop, operand: object) -> object:
    """`-x`, `+x`, `~x` or `not x`."""
    if isinstance(node, ast.USub):
        return negative(operand)
    if isinstance(node, ast.UAdd):
        return operand if isinstance(operand, int | float | Sym | Unsupported) else Unsupported(OTHER_OPERATION, "+")
    if isinstance(node, ast.Invert):
        return ~operand if type(operand) is int else Unsupported(BIT_OPERATION)
    return not operand if is_python(operand) else Unsupported(BOOLEAN_OPERATION)


def dtype_reason(dtype: object) -> str:
    """Why a `UOp` of `dtype` is skipped; empty for `weakint`."""
    if dtype == DType(WEAKINT):
        return ""
    if not isinstance(dtype, DType):
        return OTHER_OPERATION
    if dtype.name == "bool":
        return BOOLEAN_VALUE
    return FLOAT if dtype.name in FLOAT_DTYPES or dtype.name.startswith(("float", "fp8")) else FIXED_WIDTH


def variable_reason(name: object, min_val: object, max_val: object) -> str:
    """Why `UOp.variable(name, min_val, max_val)` is skipped; empty for a variable the model has."""
    if isinstance(min_val, float) or isinstance(max_val, float):
        return FLOAT
    if type(min_val) is not int or type(max_val) is not int:
        return SYMBOLIC_BOUND
    if not isinstance(name, str) or not name.isidentifier():
        raise PortError(f"a variable named {name!r}")
    if name in RESERVED:
        return RESERVED_NAME
    return EMPTY_DOMAIN if min_val > max_val else ""


def make_variable(name: object, min_val: object, max_val: object, dtype: object = DType(WEAKINT)) -> Sym | Unsupported:
    """`UOp.variable(name, min_val, max_val, dtype)`."""
    unsupported = first_unsupported(min_val, max_val)
    reason = dtype_reason(dtype) or (unsupported.reason if unsupported else variable_reason(name, min_val, max_val))
    if reason or not isinstance(name, str) or type(min_val) is not int or type(max_val) is not int:
        return Unsupported(reason, str(name) if reason in (RESERVED_NAME, EMPTY_DOMAIN) else "")
    return Sym(name, (Variable(name, tuple(interval_facts(name, min_val, max_val)), min_val, max_val),))


def division_interval(name: str, dividend: tuple[int, int], divisor: tuple[int, int]) -> tuple[int, int] | None:
    """The interval of `floordiv` or `mod` (`name`) of a dividend and a divisor interval; None when it spans zero."""
    (a, b), (c, d) = dividend, divisor
    if c <= 0 <= d:
        return None
    if name == "floordiv":
        quotients = (a // c, a // d, b // c, b // d)
        return min(quotients), max(quotients)
    return (0, d - 1) if c > 0 else (c + 1, 0)


def combine_intervals(name: str, parts: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """The interval of the operation `name` of operands in the intervals `parts`."""
    if name == "neg":
        return -parts[0][1], -parts[0][0]
    if name in ("min", "max"):
        pick = min if name == "min" else max
        return pick(part[0] for part in parts), pick(part[1] for part in parts)
    (a, b), (c, d) = parts
    products = (a * c, a * d, b * c, b * d)
    exact = {"+": (a + c, b + d), "-": (a - d, b - c), "*": (min(products), max(products))}
    return exact[name] if name in exact else division_interval(name, (a, b), (c, d))


def interval_of(expr: Expr, bounds: dict[str, tuple[int, int]]) -> tuple[int, int] | None:
    """Literal bounds of `expr` over the domains `bounds` by interval arithmetic; None where a divisor spans zero."""
    if isinstance(expr, int):
        return expr, expr
    if isinstance(expr, str):
        return bounds[expr]
    parts = [interval_of(arg, bounds) for arg in expr.args]
    known = [part for part in parts if part is not None]
    return combine_intervals(expr.name, known) if len(known) == len(parts) else None


def interval(expr: Expr, variables: Iterable[Variable]) -> tuple[int, int] | None:
    """Literal bounds of `expr` over the variable domains by interval arithmetic; None where a divisor spans zero."""
    return interval_of(expr, {variable.name: (variable.low, variable.high) for variable in variables})


def bounded_index(name: str, end: object) -> Sym | Unsupported:
    """The variable `name` in [0, end): `UOp.range` and `UOp.special`."""
    syms = integers(end)
    if isinstance(syms, Unsupported):
        return syms
    end_expr = syms[0].expression
    limits = interval(end_expr, syms[0].variables)
    if limits is None:
        raise PortError(f"no bounds for the end {text(end_expr)} of {name}")
    if limits[1] < 1:
        return Unsupported(EMPTY_DOMAIN, name)
    if isinstance(end_expr, int):
        facts = tuple(interval_facts(name, 0, end_expr - 1))
    else:
        facts = (f"0 <= {name}", f"{name} < {text(end_expr)}")
    variables = merged(syms[0], Sym(name, (Variable(name, facts, 0, limits[1] - 1),)))
    return variables if isinstance(variables, Unsupported) else Sym(name, variables)


def loop_range(end: object, axis_id: object, axis_type: object = None, *, dtype: object = DType(WEAKINT)) -> object:
    """`UOp.range(end, axis_id, axis_type, dtype=)`: the variable `r<axis_id>`, as the renderer names it (`range_str`).

    The axis type changes neither the bounds nor the name of a range of an integer dtype.
    """
    del axis_type
    if reason := dtype_reason(dtype):
        return Unsupported(reason)
    if type(axis_id) is not int:
        return Unsupported(OTHER_OPERATION, "range axis")
    return bounded_index(f"r{axis_id}" if axis_id >= 0 else f"rm{-axis_id}", end)


def special(end: object, name: object) -> Sym | Unsupported:
    """`UOp.special(end, name)`: the variable `name` in [0, end)."""
    if not isinstance(name, str):
        return Unsupported(OTHER_OPERATION, "special")
    return bounded_index(name, end)


def constant(b: object, dtype: object = None) -> object:
    """`UOp.const(b, dtype)`."""
    if dtype is not None and (reason := dtype_reason(dtype)):
        return Unsupported(reason)
    return as_sym(b)


def divisors(node: Node) -> list[Expr]:
    """The divisor of each division and remainder in `node`."""
    if isinstance(node, Relation):
        return divisors(node.left) + divisors(node.right)
    if isinstance(node, Conjunction):
        return [divisor for item in node.relations for divisor in divisors(item)]
    if not isinstance(node, Op):
        return []
    own = [node.args[1]] if node.name in ("floordiv", "mod") else []
    return own + [divisor for arg in node.args for divisor in divisors(arg)]


@dataclasses.dataclass(frozen=True)
class Given:
    """The facts of a claim: the domains of its variables, then the relations of a gate."""

    variables: tuple[Variable, ...]
    relations: tuple[Relation, ...] = ()

    def facts(self) -> tuple[str, ...]:
        """The facts as relations of the corpus syntax."""
        domains = tuple(fact for variable in self.variables for fact in variable.facts)
        return domains + tuple(item.text() for item in self.relations)

    def check(self, *nodes: Node) -> None:
        """Raises a SkipError when interval arithmetic does not prove a divisor of `nodes` or of the gate nonzero."""
        for node in (*nodes, *self.relations):
            for divisor in divisors(node):
                limits = interval(divisor, self.variables)
                if limits is None or limits[0] <= 0 <= limits[1]:
                    raise SkipError(DIVISOR_ZERO, text(divisor))


@dataclasses.dataclass(frozen=True)
class Gate:
    """The gate of a load as facts: its relations and the `UOp`s that hold their variables."""

    relations: tuple[Relation, ...] = ()
    syms: tuple[Sym, ...] = ()


NO_GATE = Gate()


def claimed(value: object) -> Sym:
    """The `UOp` a claim is about; a SkipError when the model does not have it."""
    sym = as_sym(value)
    if isinstance(sym, Unsupported):
        raise SkipError(sym.reason, sym.detail)
    return sym


def given(*syms: Sym, gate: Gate = NO_GATE) -> Given:
    """The facts of a claim on `syms` and a gate; a SkipError on a name clash."""
    variables = merged(*gate.syms, *syms)
    if isinstance(variables, Unsupported):
        raise SkipError(variables.reason, variables.detail)
    return Given(variables, gate.relations)


def relation_query(old: Sym, node: Relation, after: object, gate: Gate) -> Query:
    """`prove old` with the answer `after`, `True` or `False`."""
    if isinstance(after, Unsupported):
        raise SkipError(after.reason, after.detail)
    if not isinstance(after, bool):
        raise SkipError(BOOLEAN_RESULT)
    facts = given(old, gate=gate)
    facts.check(node)
    return Query("prove", node.text(), facts.facts(), str(after))


def simplified(before: object, after: object, gate: Gate = NO_GATE) -> list[Query]:
    """The queries of `before` simplifying to `after`; `prove before` when `before` is a relation and `after` a bool.

    An integer simplification gives the queries of `base.simplification`, none when the two texts are equal.
    """
    old = claimed(before)
    if isinstance(old.node, Conjunction):
        raise SkipError(BOOLEAN_OPERATION)
    if isinstance(old.node, Relation):
        return [relation_query(old, old.node, after, gate)]
    new = claimed(after)
    if new.boolean:
        raise PortError(f"an integer simplified to a relation: {new.node}")
    facts = given(old, new, gate=gate)
    facts.check(old.node, new.node)
    return list(simplification(text(old.expression), text(new.expression), facts.facts()))


def simplification_case(before: object, after: object, gate: Gate = NO_GATE) -> list[Query]:
    """`simplified`, and a SkipError (`unchanged`) when it gives no query."""
    queries = simplified(before, after, gate)
    if not queries:
        raise SkipError(UNCHANGED)
    return queries


def range_query(subject: object, low: object, high: object) -> list[Query]:
    """`range subject` with `low,high`, `-inf` or `inf` for None; `prove` for a relation with a decided value."""
    sym = claimed(subject)
    if unsupported := first_unsupported(low, high):
        raise SkipError(unsupported.reason, unsupported.detail)
    if isinstance(sym.node, Conjunction):
        raise SkipError(BOOLEAN_OPERATION)
    facts = given(sym)
    facts.check(sym.node)
    if isinstance(sym.node, Relation):
        if boolean(low) is True or boolean(high) is False:
            return [Query("prove", sym.node.text(), facts.facts(), str(boolean(low) is True))]
        raise SkipError(UNDECIDED)
    ends: list[str] = []
    for end, missing in ((low, "-inf"), (high, "inf")):
        if isinstance(end, float):
            raise SkipError(FLOAT)
        if end is not None and type(end) is not int:
            raise PortError(f"a bound {end!r} of an integer")
        ends.append(missing if end is None else str(end))
    return [Query("range", text(sym.expression), facts.facts(), ",".join(ends))]


def gate_of(value: object) -> Gate:
    """The gate of a load; a SkipError for a gate that is not a relation or a conjunction of relations."""
    sym = claimed(value)
    if isinstance(sym.node, Relation):
        return Gate((sym.node,), (sym,))
    if isinstance(sym.node, Conjunction):
        return Gate(sym.node.relations, (sym,))
    raise SkipError(BOOLEAN_VALUE)


@dataclasses.dataclass
class TestRun:
    """The cases of one test method, in the order its assertion sites run."""

    file: str
    test: str
    line: int
    cases: list[Case] = dataclasses.field(default_factory=list)
    # Each subject with one bound asserted and the other not yet: subject -> (end, line, value).
    pending: dict[object, tuple[str, int, object]] = dataclasses.field(default_factory=dict)
    first_call: str = ""
    # The reason that replaces the reason of every case: from the test's decorators or an enclosing `try`.
    overriding: str = ""

    def stated(self, line: int, build: Callable[[], list[Query]]) -> None:
        """Adds the case whose queries `build()` returns, or a skipped case when it raises a SkipError."""
        try:
            queries = build()
        except SkipError as error:
            self.skip(line, *error.args)
            return
        if self.overriding:
            self.skip(line, self.overriding)
        else:
            self.cases.append(Case(self.file, line, self.test, tuple(queries)))

    def skip(self, line: int, reason: str, detail: str = "") -> None:
        """Adds a skipped case."""
        if self.overriding:
            reason, detail = self.overriding, ""
        self.cases.append(Case(self.file, line, self.test, skipped=reason, detail=detail))

    def bound(self, line: int, claim: Bound, value: object) -> None:
        """`assertEqual(u.vmin, value)` or `vmax`: a range once the other end of the same `u` is asserted."""
        other = "vmax" if claim.end == "vmin" else "vmin"
        key = claim.subject
        if key in self.pending and self.pending[key][0] == other:
            _end, first, other_value = self.pending.pop(key)
            low, high = (value, other_value) if claim.end == "vmin" else (other_value, value)
            self.stated(first, lambda: range_query(key, low, high))
            return
        self.flush(key)
        self.pending[key] = (claim.end, line, value)

    def flush(self, key: object = None) -> None:
        """States each bound asserted alone: of the subject `key`, or of every subject."""
        for subject in [key] if key is not None else list(self.pending):
            if subject not in self.pending:
                continue
            end, line, value = self.pending.pop(subject)
            low, high = (value, None) if end == "vmin" else (None, value)
            self.stated(line, lambda subject=subject, low=low, high=high: range_query(subject, low, high))

    def finish(self) -> list[Case]:
        """The cases; one skipped case when the test has no assertion site."""
        self.flush()
        if not self.cases:
            reason, detail = (self.overriding, "") if self.overriding else (NO_CLAIM, self.first_call)
            self.cases.append(Case(self.file, self.line, self.test, skipped=reason, detail=detail))
        return self.cases


def rendered(source: object, before: object, *, render: bool = False) -> object:
    """A rendered text over the variables of `before`: Python for `eval`, or the text of `UOp.render` with `render`.

    In Python, as `check_uop_against_string` evaluates it, `max` and `min` are the builtins; in a rendered text, `max`
    is `Ops.MAX`. A PortError names any other name that is not a variable of `before`.
    """
    if isinstance(source, Unsupported):
        raise SkipError(source.reason, source.detail)
    if not isinstance(source, str):
        raise PortError(f"a rendered form {source!r} that is not a string")
    sym = claimed(before)
    names: dict[str, object] = {variable.name: Sym(variable.name, (variable,)) for variable in sym.variables}
    names.update({"True": True, "False": False, "max": Builtin("rendered max" if render else "max")})
    if not render:
        names["min"] = Builtin("min")
    tree = ast.parse(source.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in names:
            raise PortError(f"the rendered form {source!r} names {node.id}, a variable the claim does not have")
    return Evaluator(TestRun("", "", 0)).value(tree.body, Scope(None, names))


def gated_simplification(gate: object, index: object, expected: object) -> list[Query]:
    """The simplification of a load's index to its rendered text under the facts of the load's gate."""
    facts = gate_of(gate)
    return simplification_case(index, rendered(expected, index), facts)


# Names that the model gives meaning to; a module-level function of one of these names is not evaluated.
KNOWN_NAMES: dict[str, object] = {
    "UOp": Opaque("UOp"),
    "Ops": Opaque("Ops"),
    "dtypes": Opaque("dtypes"),
    "functools": Opaque("functools"),
    "Context": Opaque("Context"),
    "math": Unsupported(FLOAT),
    "Invalid": Unsupported(INVALID),
    **{
        name: Builtin(name)
        for name in (
            "graph_rewrite",
            "check_uop_against_string",
            "get_gated_load_uop",
            "get_load_image_uop",
            "range",
            "len",
            "min",
            "max",
            "abs",
            "tuple",
            "list",
            "zip",
        )
    },
}
PYTHON_BUILTINS: dict[str, Callable[..., object]] = {
    "range": lambda *args: tuple(range(*args)),
    "len": len,
    "min": min,
    "max": max,
    "abs": abs,
    "tuple": tuple,
    "list": list,
    "zip": lambda *args: tuple(zip(*args, strict=False)),
}
UOP_FUNCTIONS: dict[str, Callable[..., object]] = {
    "variable": make_variable,
    "const": constant,
    "range": loop_range,
    "special": special,
    "invalid": lambda: Unsupported(INVALID),
}


def attribute(receiver: object, name: str) -> object:
    """`receiver.name`: a dtype, an `Ops` member, a bound, or a method to call."""
    namespaces: dict[object, Callable[[str], object]] = {Opaque("dtypes"): DType, Opaque("Ops"): OpName}
    if isinstance(receiver, Opaque) and receiver in namespaces:
        return namespaces[receiver](name)
    subject = receiver.subject if isinstance(receiver, Simplified) else receiver
    markers: dict[str, object] = {"vmin": Bound(subject, "vmin"), "vmax": Bound(subject, "vmax")}
    markers["_min_max"] = Bounds(subject)
    if name in ("arg", "val") and isinstance(receiver, Simplified):
        markers[name] = receiver
    if isinstance(receiver, Unsupported) and name not in (*markers, "simplify", "ssimplify", "render", "where"):
        markers[name] = receiver
    if name in markers:
        return markers[name]
    plain = ("arg", "val", "op", "src", "dtype", "expr", "min", "max", "is_bound_var")
    return Unsupported(OTHER_OPERATION, name) if name in plain else Method(receiver, name)


def marker_method(receiver: object, name: str) -> object:
    """`simplify`, `ssimplify`, `render` or `where` of any value."""
    if name == "where":
        return Unsupported(WHERE)
    if name == "render":
        rendered_value = receiver.subject if isinstance(receiver, Simplified) else receiver
        return (
            Rendered(rendered_value) if isinstance(rendered_value, Sym | Unsupported) else Unsupported(OTHER_OPERATION)
        )
    return receiver if isinstance(receiver, Simplified) else Simplified(receiver)


def sym_method(receiver: Sym, name: str, args: list[object], keywords: dict[str, object]) -> object:
    """A method of a `UOp` of the model."""
    one: dict[str, Callable[[object], object]] = {
        "maximum": lambda other: combine("max", receiver, other),
        "minimum": lambda other: combine("min", receiver, other),
        "eq": lambda other: equality(receiver, False, other),
        "ne": lambda other: equality(receiver, True, other),
        "ufix": as_sym,
        "const_like": as_sym,
    }
    if name in one and len(args) == 1 and not keywords:
        return one[name](args[0])
    if name == "logical_not" and not args:
        return logical_not(receiver)
    if name == "alu" and args and isinstance(args[0], OpName):
        operation = args[0].name
        return (
            combine(ALU[operation], receiver, *args[1:])
            if operation in ALU
            else Unsupported(OTHER_OPERATION, operation)
        )
    if name == "cast":
        target = args[0] if args else keywords.get("dtype")
        return receiver if target == DType(WEAKINT) and not receiver.boolean else Unsupported(CAST)
    reasons = {"valid": INVALID, "bitcast": CAST, "reciprocal": FLOAT, "trunc": CAST}
    return Unsupported(reasons.get(name, OTHER_OPERATION), "" if name in reasons else name)


def python_compare(ops: Sequence[ast.cmpop], values: Sequence[object]) -> object:
    """A chain of comparisons of Python values; Unsupported for `is`, `in` or values Python does not order."""
    if not all(type(op) in PYTHON_COMPARE for op in ops):
        return Unsupported(OTHER_OPERATION, "comparison")
    try:
        return all(
            PYTHON_COMPARE[type(op)](left, right) for op, left, right in zip(ops, values, values[1:], strict=False)
        )
    except TypeError as error:
        return Unsupported(OTHER_OPERATION, str(error))


def check_parameters(arguments: ast.arguments) -> str:
    """The construct of a parameter list the evaluator does not model; empty for positional parameters only."""
    if arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or arguments.kwarg:
        return "parameters other than positional ones"
    return ""


class Evaluator:
    """Evaluates the statements of one test method over the model and adds its cases to a TestRun."""

    def __init__(self, run: TestRun, class_name: str = "") -> None:
        self.run = run
        self.class_name = class_name
        # The lines of the calls of the test's own functions that are running, outermost first.
        self.call_sites: list[int] = []
        self.statements: dict[type[ast.stmt], Callable[[Any, Scope], Returned | None]] = {
            ast.Assign: self.assign,
            ast.AnnAssign: self.annotated_assign,
            ast.AugAssign: self.augmented_assign,
            ast.Expr: lambda node, scope: self.discard(self.value(node.value, scope)),
            ast.For: self.for_loop,
            ast.With: self.with_block,
            ast.Try: self.try_block,
            ast.If: self.if_block,
            ast.Assert: self.assertion,
            ast.FunctionDef: self.function,
            ast.Return: lambda node, scope: Returned(None if node.value is None else self.value(node.value, scope)),
            ast.Import: self.imports,
            ast.ImportFrom: self.imports,
            ast.Pass: lambda _node, _scope: None,
        }
        self.expressions: dict[type[ast.expr], Callable[[Any, Scope], object]] = {
            ast.Constant: lambda node, _scope: node.value,
            ast.Name: lambda node, scope: scope.lookup(node.id),
            ast.Attribute: lambda node, scope: attribute(self.value(node.value, scope), node.attr),
            ast.Call: self.call_node,
            ast.BinOp: lambda node, scope: binary(node.op, self.value(node.left, scope), self.value(node.right, scope)),
            ast.UnaryOp: lambda node, scope: unary(node.op, self.value(node.operand, scope)),
            ast.Compare: self.compare,
            ast.Tuple: lambda node, scope: tuple(self.value(element, scope) for element in node.elts),
            ast.List: lambda node, scope: [self.value(element, scope) for element in node.elts],
            ast.JoinedStr: self.joined_string,
            ast.Lambda: self.lambda_value,
            ast.NamedExpr: self.named,
            ast.Subscript: self.subscript,
            ast.BoolOp: self.boolean_operation,
            ast.IfExp: self.conditional,
            ast.ListComp: self.comprehension,
        }

    def site(self, line: int) -> int:
        """The line of a claim: the test's call of its own function when the claim is inside one."""
        return self.call_sites[0] if self.call_sites else line

    @staticmethod
    def discard(_value: object) -> None:
        """Drops the value of an expression statement."""

    # Statements.

    def block(self, statements: Sequence[ast.stmt], scope: Scope) -> Returned | None:
        """Runs `statements`; the value of a `return` among them."""
        for statement in statements:
            handler = self.statements.get(type(statement))
            if handler is None:
                raise RefusedError(f"{type(statement).__name__.lower()} statement")
            if (result := handler(statement, scope)) is not None:
                return result
        return None

    def bind(self, target: ast.expr, value: object, scope: Scope) -> None:
        """Binds the names of an assignment target: a name, or a tuple or list of targets."""
        if isinstance(target, ast.Name):
            scope.names[target.id] = value
            return
        if not isinstance(target, ast.Tuple | ast.List):
            raise RefusedError(f"assignment to {type(target).__name__.lower()}")
        if any(isinstance(element, ast.Starred) for element in target.elts):
            raise RefusedError("assignment to starred")
        if isinstance(value, Unsupported | Opaque):
            values: list[object] = [value] * len(target.elts)
        elif isinstance(value, tuple | list) and len(items(value)) == len(target.elts):
            values = items(value)
        else:
            raise RefusedError(f"unpacking of {describe(value)}")
        for item, element in zip(values, target.elts, strict=True):
            self.bind(element, item, scope)

    def assign(self, node: ast.Assign, scope: Scope) -> None:
        """`a = ...`, `a, b = ...`."""
        assigned = self.value(node.value, scope)
        for target in node.targets:
            self.bind(target, assigned, scope)

    def annotated_assign(self, node: ast.AnnAssign, scope: Scope) -> None:
        """`a: T = ...`, or a declaration `a: T`."""
        if not isinstance(node.target, ast.Name):
            raise RefusedError("annotated assignment to an attribute")
        if node.value is not None:
            self.bind(node.target, self.value(node.value, scope), scope)

    def augmented_assign(self, node: ast.AugAssign, scope: Scope) -> None:
        """`a += ...` and the like on a name."""
        if not isinstance(node.target, ast.Name):
            raise RefusedError("augmented assignment to an attribute")
        scope.names[node.target.id] = binary(node.op, scope.lookup(node.target.id), self.value(node.value, scope))

    def for_loop(self, node: ast.For, scope: Scope) -> Returned | None:
        """`for x in sequence` over a tuple or a list, without `else`."""
        if node.orelse:
            raise RefusedError("for ... else")
        sequence = self.value(node.iter, scope)
        if not isinstance(sequence, tuple | list):
            raise RefusedError(f"loop over {describe(sequence)}")
        for item in items(sequence):
            self.bind(node.target, item, scope)
            if (result := self.block(node.body, scope)) is not None:
                return result
        return None

    def with_block(self, node: ast.With, scope: Scope) -> Returned | None:
        """`with self.assertRaises(...)` is one assertion site, and its body does not run; a plain context runs it."""
        for item in node.items:
            context = item.context_expr
            function = context.func if isinstance(context, ast.Call) else context
            name = function.attr if isinstance(function, ast.Attribute) else ast.unparse(function)
            if item.optional_vars is not None:
                raise RefusedError("with ... as")
            if name.startswith("assertRaises"):
                self.run.skip(self.site(node.lineno), OTHER_ASSERTION, name)
                self.note_call(name)
                return None
            if name not in PLAIN_CONTEXTS:
                raise RefusedError(f"with {name}")
        return self.block(node.body, scope)

    def try_block(self, node: ast.Try, scope: Scope) -> Returned | None:
        """`try: claims except AssertionError: other claims`: the claims of both are alternatives."""
        if node.orelse or node.finalbody:
            raise RefusedError("try with else or finally")
        for handler in node.handlers:
            if not (isinstance(handler.type, ast.Name) and handler.type.id == "AssertionError") or handler.name:
                raise RefusedError("except other than AssertionError")
        overriding = self.run.overriding
        self.run.overriding = overriding or ALTERNATIVES
        try:
            result = self.block(node.body, scope)
            for handler in node.handlers:
                result = result or self.block(handler.body, scope)
        finally:
            self.run.overriding = overriding
        return result

    def if_block(self, node: ast.If, scope: Scope) -> Returned | None:
        """`if` on a Python value."""
        condition = self.value(node.test, scope)
        if not is_python(condition):
            raise RefusedError(f"if on {describe(condition)}")
        return self.block(node.body if condition else node.orelse, scope)

    def function(self, node: ast.FunctionDef, scope: Scope) -> None:
        """A nested `def` with positional parameters and no decorator; any other `def` is refused when called."""
        construct = "decorated function" if node.decorator_list else check_parameters(node.args)
        if construct:
            scope.names[node.name] = Refused(construct)
            return
        defaults = tuple(self.value(default, scope) for default in node.args.defaults)
        parameters = tuple(arg.arg for arg in node.args.args)
        scope.names[node.name] = Closure(parameters, defaults, node.body, scope)

    def imports(self, node: ast.Import | ast.ImportFrom, scope: Scope) -> None:
        """An import inside a test binds its names to what the model knows of them."""
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            scope.names[name] = KNOWN_NAMES.get(alias.name, Opaque(alias.name))

    def assertion(self, node: ast.Assert, scope: Scope) -> None:
        """`assert u.vmin == a and u.vmax == b`: bounds; another `assert` is an `other assertion` case."""
        test = node.test
        parts = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
        compares = [
            part
            for part in parts
            if isinstance(part, ast.Compare) and len(part.ops) == 1 and isinstance(part.ops[0], ast.Eq)
        ]
        lefts = [self.value(part.left, scope) for part in compares]
        if len(compares) != len(parts) or not all(isinstance(left, Bound) for left in lefts):
            self.run.skip(self.site(node.lineno), OTHER_ASSERTION, "assert")
            return
        for part, left in zip(compares, lefts, strict=True):
            if isinstance(left, Bound):
                self.run.bound(self.site(part.lineno), left, self.value(part.comparators[0], scope))

    def note_call(self, name: str) -> None:
        """Remembers the first `self.` method a test calls."""
        self.run.first_call = self.run.first_call or name

    # Expressions.

    def value(self, node: ast.expr, scope: Scope) -> object:
        """The value of an expression; Unsupported for an expression outside the modelled set."""
        handler = self.expressions.get(type(node))
        return Unsupported(OTHER_OPERATION, type(node).__name__) if handler is None else handler(node, scope)

    def joined_string(self, node: ast.JoinedStr, scope: Scope) -> object:
        """An f-string of Python values without format specifications or conversions."""
        parts: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                parts.append(str(part.value))
                continue
            plain = isinstance(part, ast.FormattedValue) and part.format_spec is None and part.conversion == -1
            formatted = self.value(part.value, scope) if isinstance(part, ast.FormattedValue) else None
            if not plain or not is_python(formatted):
                return Unsupported(OTHER_OPERATION, "f-string")
            parts.append(str(formatted))
        return "".join(parts)

    def lambda_value(self, node: ast.Lambda, scope: Scope) -> object:
        """A lambda with positional parameters."""
        if construct := check_parameters(node.args):
            return Refused(construct)
        defaults = tuple(self.value(default, scope) for default in node.args.defaults)
        return Closure(tuple(arg.arg for arg in node.args.args), defaults, node.body, scope)

    def named(self, node: ast.NamedExpr, scope: Scope) -> object:
        """`name := value`."""
        result = self.value(node.value, scope)
        self.bind(node.target, result, scope)
        return result

    def subscript(self, node: ast.Subscript, scope: Scope) -> object:
        """`container[index]` of a tuple or a list and an int."""
        outer = self.value(node.value, scope)
        if isinstance(outer, Unsupported):
            return outer
        container, index = items(outer), self.value(node.slice, scope)
        if (
            not isinstance(outer, tuple | list)
            or type(index) is not int
            or not -len(container) <= index < len(container)
        ):
            return Unsupported(OTHER_OPERATION, "subscript")
        return container[index]

    def boolean_operation(self, node: ast.BoolOp, scope: Scope) -> object:
        """`a and b`, `a or b` of Python values, with Python's short circuit: the value of the deciding operand."""
        result: object = None
        for item in node.values:
            result = self.value(item, scope)
            if not is_python(result):
                return Unsupported(BOOLEAN_OPERATION)
            if bool(result) == isinstance(node.op, ast.Or):
                return result
        return result

    def conditional(self, node: ast.IfExp, scope: Scope) -> object:
        """`a if c else b` on a Python condition."""
        condition = self.value(node.test, scope)
        if not is_python(condition):
            return Unsupported(BOOLEAN_OPERATION)
        return self.value(node.body if condition else node.orelse, scope)

    def comprehension(self, node: ast.ListComp, scope: Scope) -> object:
        """`[f(x) for x in sequence if c]` with one `for` over a tuple or a list, and conditions on Python values."""
        generator = node.generators[0]
        sequence = self.value(generator.iter, scope)
        if len(node.generators) != 1 or generator.is_async or not isinstance(sequence, tuple | list):
            return Unsupported(OTHER_OPERATION, "comprehension")
        inner, result = Scope(scope), []
        for item in items(sequence):
            self.bind(generator.target, item, inner)
            conditions = [self.value(condition, inner) for condition in generator.ifs]
            if not all(is_python(condition) for condition in conditions):
                return Unsupported(BOOLEAN_OPERATION)
            if all(conditions):
                result.append(self.value(node.elt, inner))
        return result

    def compare(self, node: ast.Compare, scope: Scope) -> object:
        """A comparison of Python numbers, or a relation of `UOp`s."""
        values = [self.value(node.left, scope), *(self.value(item, scope) for item in node.comparators)]
        if all(is_python(item) for item in values):
            return python_compare(node.ops, values)
        if unsupported := first_unsupported(*values):
            return unsupported
        if len(node.ops) != 1 or type(node.ops[0]) not in COMPARISONS:
            # Python's `==` on two UOps is identity, and a chain of comparisons is a Python `and`.
            return Unsupported(OTHER_OPERATION, type(node.ops[0]).__name__)
        left = as_sym(values[0])
        if isinstance(node.ops[0], ast.NotEq) and isinstance(left, Sym) and left.boolean:
            return equality(left, True, values[1])
        return relation(COMPARISONS[type(node.ops[0])], values[0], values[1])

    def call_node(self, node: ast.Call, scope: Scope) -> object:
        """A call: its function, positional and keyword arguments."""
        function = self.value(node.func, scope)
        args: list[object] = []
        for arg in node.args:
            if not isinstance(arg, ast.Starred):
                args.append(self.value(arg, scope))
                continue
            expanded = self.value(arg.value, scope)
            if not isinstance(expanded, tuple | list):
                raise RefusedError(f"starred argument of {describe(expanded)}")
            args += items(expanded)
        if any(keyword.arg is None for keyword in node.keywords):
            raise RefusedError("** argument")
        keywords = {keyword.arg: self.value(keyword.value, scope) for keyword in node.keywords if keyword.arg}
        return self.call(function, args, keywords, node.lineno)

    def call(self, function: object, args: list[object], keywords: dict[str, object], line: int) -> object:
        """Calls `function`."""
        if isinstance(function, Closure):
            return self.invoke(function, args, keywords, line)
        if isinstance(function, Refused):
            raise RefusedError(function.construct)
        if isinstance(function, Builtin):
            return self.builtin(function.name, args, keywords, line)
        if isinstance(function, Method):
            return self.method(function.receiver, function.name, args, keywords, line)
        if isinstance(function, Unsupported):
            return function
        return Unsupported(OTHER_OPERATION, describe(function))

    def invoke(self, closure: Closure, args: list[object], keywords: dict[str, object], line: int) -> object:
        """Runs a function or a lambda of the test file; a call that does not fit its parameters is refused."""
        parameters = closure.parameters
        names = dict(zip(parameters[len(parameters) - len(closure.defaults) :], closure.defaults, strict=True))
        names.update(zip(parameters, args, strict=False))
        names.update(keywords)
        repeated = set(parameters[: len(args)]) & set(keywords)
        if len(args) > len(parameters) or repeated or set(names) != set(parameters):
            raise RefusedError("call that does not fit the parameters")
        inner = Scope(closure.scope, names)
        self.call_sites.append(line)
        try:
            if isinstance(closure.body, ast.expr):
                return self.value(closure.body, inner)
            result = self.block(closure.body, inner)
        finally:
            self.call_sites.pop()
        return None if result is None else result.value

    def builtin(self, name: str, args: list[object], keywords: dict[str, object], line: int) -> object:
        """A Python builtin, `graph_rewrite`, `check_uop_against_string` or a load of test_simplify_valid_idx.py."""
        if name == "check_uop_against_string":
            before, expected = args[1], args[2]
            self.run.stated(self.site(line), lambda: simplification_case(before, rendered(expected, before)))
            return None
        functions: dict[str, Callable[[], object]] = {
            "graph_rewrite": lambda: Simplified(args[0]),
            "get_gated_load_uop": lambda: GatedLoad(args[0], (args[1],)),
            "get_load_image_uop": lambda: GatedLoad(args[1], tuple(items(args[2]))),
            "rendered max": lambda: combine("max", *args) if len(args) == 2 else Unsupported(OTHER_OPERATION, "max"),
        }
        if name in functions:
            return functions[name]()
        if not all(is_python(arg) for arg in args) or keywords:
            return Unsupported(PYTHON_BUILTIN, name)
        numbers = [arg for arg in args if type(arg) is int]
        try:
            if name == "range" and (len(numbers) != len(args) or len(range(*numbers)) > LONGEST_RANGE):
                return Unsupported(OTHER_OPERATION, "range")
            return PYTHON_BUILTINS[name](*args)
        except (TypeError, ValueError) as error:
            return Unsupported(OTHER_OPERATION, str(error))

    def method(self, receiver: object, name: str, args: list[object], keywords: dict[str, object], line: int) -> object:
        """`receiver.name(*args, **keywords)`."""
        if isinstance(receiver, SelfRef):
            return self.self_method(name, args, keywords, line)
        if name in ("simplify", "ssimplify", "render", "where"):
            return marker_method(receiver, name)
        if isinstance(receiver, Opaque):
            return self.library_call(receiver, name, args, keywords, line)
        if isinstance(receiver, Sym):
            return sym_method(receiver, name, args, keywords)
        return receiver if isinstance(receiver, Unsupported) else Unsupported(OTHER_OPERATION, name)

    def library_call(
        self, receiver: Opaque, name: str, args: list[object], keywords: dict[str, object], line: int
    ) -> object:
        """A function of `UOp` or `functools`."""
        if receiver == Opaque("UOp") and name in UOP_FUNCTIONS:
            try:
                return UOP_FUNCTIONS[name](*args, **keywords)
            except TypeError as error:
                raise PortError(f"line {line}: UOp.{name} of {args!r} {keywords!r}: {error}") from error
        if receiver == Opaque("functools") and name == "reduce" and len(args) == 2 and items(args[1]):
            return functools.reduce(lambda a, b: self.call(args[0], [a, b], {}, line), items(args[1]))
        return Unsupported(OTHER_OPERATION, name)

    def self_method(self, name: str, args: list[object], keywords: dict[str, object], line: int) -> object:
        """A method of the test class: a claim, `subTest`, or another assertion or helper, each one case."""
        claims: dict[str, Callable[..., None]] = {
            "helper_test_variable": self.helper_test_variable,
            "assertEqual": functools.partial(self.assert_equal, "assertEqual"),
            "assertIs": functools.partial(self.assert_equal, "assertIs"),
            "assertIn": self.assert_in,
        }
        if self.class_name in ("TestValidIdxSimplification", "TestImageSimplification"):
            claims["check"] = self.index_check
        if name in claims:
            unknown = set(keywords) - CLAIM_KEYWORDS[name]
            if unknown:
                raise PortError(f"line {line}: {name} with the keyword arguments {sorted(unknown)}")
            claims[name](self.site(line), *args, **{key: value for key, value in keywords.items() if key != "msg"})
            return None
        if name != "subTest":
            assertion = name.startswith(("assert", "fail"))
            self.run.skip(self.site(line), OTHER_ASSERTION if assertion else OTHER_HELPER, name)
            self.note_call(name)
        return Unsupported(OTHER_OPERATION, name)

    # Claims.

    def helper_test_variable(
        self, line: int, v: object, low: object, high: object, s: object, **_options: object
    ) -> None:
        """`helper_test_variable(v, vmin, vmax, rendered)`: the range and the simplification of `v`."""

        def build() -> list[Query]:
            before = claimed(v)
            after = rendered(s, before)
            if before.boolean:
                return simplified(before, after)
            return range_query(before, low, high) + simplified(before, after)

        self.run.stated(line, build)

    @staticmethod
    def reason(value: object, reason: str, detail: str) -> tuple[str, str]:
        """The reason of an Unsupported `value`, or `reason` and `detail`."""
        return (value.reason, value.detail) if isinstance(value, Unsupported) else (reason, detail)

    def assert_equal(self, method: str, line: int, first: object, second: object, _message: object = None) -> None:
        """`assertEqual` or `assertIs` (`method`) of a bound, bounds or a simplified `UOp`, with its expected value.

        Of any other value, it is an `other assertion` case.
        """
        pair = items(second)
        if isinstance(first, Bound):
            self.run.bound(line, first, second)
        elif isinstance(first, Bounds) and len(pair) == 2:
            self.run.stated(line, lambda: range_query(first.subject, pair[0], pair[1]))
        elif isinstance(first, tuple) and len(first) == 2 and all(isinstance(item, Bound) for item in items(first)):
            for bound, end in zip(items(first), pair if len(pair) == 2 else [second, second], strict=True):
                if isinstance(bound, Bound):
                    self.run.bound(line, bound, end)
        elif isinstance(first, Simplified) and isinstance(second, Simplified | Rendered | Bound | Bounds):
            self.run.skip(line, *self.reason(first.subject, OTHER_OPERATION, "two simplified values"))
        elif isinstance(first, Simplified):
            self.run.stated(line, lambda: simplification_case(first.subject, second))
        elif isinstance(first, Rendered) and isinstance(second, str):
            self.run.stated(
                line, lambda: simplification_case(first.subject, rendered(second, first.subject, render=True))
            )
        else:
            self.run.skip(line, OTHER_ASSERTION, method)

    def assert_in(self, line: int, first: object, second: object, _message: object = None) -> None:
        """`assertIn(u.render(), (rendered,))`: any of the rendered texts; only a tuple of one text is stated."""
        texts = items(second)
        if not isinstance(first, Rendered):
            self.run.skip(line, OTHER_ASSERTION, "assertIn")
        elif isinstance(first.subject, Unsupported):
            self.run.skip(line, first.subject.reason, first.subject.detail)
        elif len(texts) > 1:
            self.run.skip(line, RENDERINGS)
        elif not texts:
            self.run.skip(line, OTHER_ASSERTION, "assertIn")
        else:
            self.run.stated(
                line, lambda: simplification_case(first.subject, rendered(texts[0], first.subject, render=True))
            )

    def index_check(self, line: int, load: object, *texts: object, **_options: object) -> None:
        """`check(load, sidx, svalid)` of a gated load, or `check(load, svalid, sidx0, sidx1)` of an image load."""
        expected = texts[:1] if self.class_name == "TestValidIdxSimplification" else texts[1:3]
        if not isinstance(load, GatedLoad) or len(load.indices) != len(expected):
            reason = self.reason(load, OTHER_OPERATION, describe(load))
            for _text in expected:
                self.run.skip(line, *reason)
        else:
            for index, source in zip(load.indices, expected, strict=True):
                self.run.stated(line, lambda index=index, source=source: gated_simplification(load.gate, index, source))
        self.run.skip(line, GATE_CLAIM)


def decorated(node: ast.FunctionDef) -> str:
    """The reason that a decorator gives every claim of a test: `expected failure` or `skipped test`; empty for none."""
    for decorator in node.decorator_list:
        name = ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
        if name == "unittest.expectedFailure":
            return EXPECTED_FAILURE
        if name.startswith("unittest.skip"):
            return SKIPPED_TEST
    return ""


class FileReader:
    """Reads the test classes of one test file and evaluates each test method."""

    def __init__(self, file: str, source: str) -> None:
        self.file = file
        self.module = ast.parse(source)
        self.scope = Scope(None, dict(KNOWN_NAMES))

    def cases(self) -> list[Case]:
        """The cases of every test method, in file order."""
        result: list[Case] = []
        for statement in self.module.body:
            if isinstance(statement, ast.FunctionDef) and statement.name not in KNOWN_NAMES:
                Evaluator(TestRun(self.file, "", 0)).function(statement, self.scope)
            elif isinstance(statement, ast.ClassDef):
                result += self.test_class(statement)
        return result

    def test_class(self, node: ast.ClassDef) -> list[Case]:
        """The cases of the test methods of a class."""
        result: list[Case] = []
        for statement in node.body:
            if isinstance(statement, ast.FunctionDef) and statement.name.startswith("test"):
                result += self.test_method(node.name, statement)
        return result

    def test_method(self, class_name: str, node: ast.FunctionDef) -> list[Case]:
        """The cases of one test method; one `unsupported construct` case when the evaluator refuses a construct."""
        test = f"{class_name}.{node.name}"
        run = TestRun(self.file, test, node.lineno, overriding=decorated(node))
        try:
            Evaluator(run, class_name).block(node.body, Scope(self.scope, {"self": SelfRef()}))
        except RefusedError as error:
            reason, detail = (run.overriding, "") if run.overriding else (UNSUPPORTED_CONSTRUCT, str(error))
            return [Case(self.file, node.lineno, test, skipped=reason, detail=detail)]
        except RecursionError as error:
            raise PortError(f"{self.file}:{node.lineno} {test}: the evaluation recurses too deeply") from error
        return run.finish()


def cases(checkout: pathlib.Path) -> list[Case]:
    """The cases of tinygrad's symbolic tests in `checkout`, in file order."""
    result: list[Case] = []
    for file in TEST_FILES:
        result += FileReader(file, (checkout / file).read_text()).cases()
    return result


PORT = Port(name="tinygrad-tests", provenance=PROVENANCE, cases=cases)
