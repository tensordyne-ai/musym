# musym for Python

The `musym` package provides Python bindings for [musym](https://github.com/tensordyne-ai/musym), a C++23 library
for symbolic integer arithmetic. Use it to reason about tensor dimensions, loop bounds and index expressions.

You may know that `n` is positive or that it is a multiple of 128 without knowing its value. musym uses such facts
to simplify expressions, prove comparisons and find integer bounds. When musym cannot establish an answer, it says so.

The [main README](https://github.com/tensordyne-ai/musym#readme) describes the expression semantics, rounding rules,
fact model and reasoning effort levels shared by C++ and Python. This document covers the Python interface and
where it differs from C++.

## Installation

```sh
pip install musym
```

The Python package is available from musym 0.2.0. It requires CPython 3.12 or later. The Linux x86-64 wheel
requires glibc 2.28 or later. It targets the CPython Stable ABI, so one wheel serves all supported CPython versions.

Free-threaded CPython builds are unsupported. Installers skip the wheel on these builds. If you build from source,
importing the extension enables the global interpreter lock.

If there is no compatible wheel, `pip` tries to build the package from source. Windows is unsupported. A source build
requires the CPython development headers, CMake 3.26 or later and the C++ dependencies listed under
[Building and testing](https://github.com/tensordyne-ai/musym#building-and-testing) (`fmt`, ISL and a C++23 compiler).
To build from a checkout, run `pip install .` in the musym source directory.

## Using musym from Python

The following example uses the same tiled loop as the [main README](https://github.com/tensordyne-ai/musym#using-musym).

```python
import musym
from musym import QueryFacts, SymInt

n = SymInt.symbol("n")
i = SymInt.symbol("i")

# The facts of a loop over full 128-element tiles.
loop = QueryFacts.from_predicates([n >= 1, n <= 4096, i >= 0, i < n.div_floor(128)])

tile = (n - 128 * i).min(128)
width = tile.simplify(loop)
in_bounds = (128 * i + tile <= n).prove(loop)
lower, upper = musym.range_of(i, loop)

print(f"tile width:  {width}")
print(f"in bounds:   {in_bounds.is_true()}")
print(f"i:           [{lower}, {upper}]")

padded = (n.round_up(128) >= n).prove(QueryFacts.from_predicates([n >= 1]))
print(f"padded >= n: {padded.is_true()}")
```

The output is:

```text
tile width:  128
in bounds:   True
i:           [0, 31]
padded >= n: True
```

`prove` returns a `Tribool`. An indeterminate result means musym proved neither the relation nor its negation.
Inspect the result with `is_true()`, `is_false()`, `is_indeterminate()` or `value_or(fallback)`.

## Python API and differences from C++

Use `help(musym)` to browse the API. Type stubs and docstrings support editor completion and signature help.

**Names and operators.** Functions and methods use `snake_case`. Many C++ free functions become methods in Python.
For example, `divFloor(n, 128)` is `n.div_floor(128)` and `makeQueryFacts` is `QueryFacts.from_predicates`.
Use `x.power(2)` for `power(x, 2)`. There is no `**` operator.

Python integers in `[-(2**63 - 1), 2**63 - 1]` convert implicitly to `SymInt`. Booleans do not. The built-in `abs(x)`
works on a `SymInt`. The built-in `min` and `max` try to convert the comparison result to `bool`, which raises
`TypeError`. Use `x.min(y)` and `x.max(y)` instead.

**Available queries.** Python exposes `simplify`, `prove`, `equivalent_to` and `SymPredicate.relation()` (in place of
`comparisonOf`). `range_of` returns `(lower, upper)`, with `None` on either side where no finite bound is proved.
`expr.affine_coefficients(x)` returns `(slope, offset)` as two `fractions.Fraction` values if musym can express
`expr` as `slope * x + offset` for the symbol `x`. Otherwise it returns `None`, even for an affine expression like
`x + y` that contains another symbol.

Of the [C++ reasoning APIs](https://github.com/tensordyne-ai/musym#reasoning-apis), `signOf`, `partialOrder`,
`divides`, `isSatisfiable`, `forwardDifference` and `nodeOf` have no Python binding. To test divisibility by a
nonzero divisor `d`, use `(x % d).equals(0).prove(facts)`.

**Division and rounding.** On a `SymInt`, `//` rounds towards negative infinity and `%` gives the remainder after
floor division, as on a Python `int`. They correspond to `div_floor` and `modulo_size`. The `/` operator raises
`TypeError`.

Use `div_ceil` to round towards positive infinity, `div_truncate` to round towards zero and `modulo` for the
remainder after division towards zero. `a.round_up(b)` computes `b * a.div_ceil(b)`. Use `div_exact` when you
know the division is exact. A literal zero divisor raises `ValueError`, or `musym.errors.EvaluationError` for
`div_exact`.

**Truth values and chained comparisons.** Writing `i < n` constructs a `SymPredicate`. Converting a `SymInt`,
`SymPredicate` or `Tribool` to `bool` raises `TypeError`. This includes implicit truth tests in `if`, `while`, `and`,
`or`, `not` and chained comparisons such as `0 <= i < n`. Comparing a `Tribool` directly with `True` or `False` also
raises `TypeError`. Test truth explicitly, for example `(i >= 0).prove(loop).is_true()`, and write two-sided bounds
as separate predicates. Use `~p` to negate a `SymPredicate`, and `~`, `&` and `|` for three-valued logic on a `Tribool`.

**Equality and dictionary keys.** On `SymInt` and `SymPredicate`, `==` and `!=` compare structure and return a `bool`.
Equal values have equal hashes, so you can use expressions and predicates as dictionary keys and set members. An integer
literal compares equal to the corresponding Python `int` and has the same hash. For example, `SymInt(128) == 128` is
`True`.

Use `a.equals(b)` and `a.not_equals(b)` to build symbolic predicates. For a symbol `x`, `x % 4 == 0` compares
structure and returns `False`. Write `(x % 4).equals(0)` to build the predicate. Use `a.equivalent_to(b, facts)`
to ask whether two expressions have the same value under the given facts.

**Facts.** A Python `SymEnv` has a single scope, so it holds one set of assumptions. Use `add_predicate` to register a
fact. `snapshot` returns a `QueryFacts` snapshot of the facts connected to the given symbol names. To reason under
several sets of assumptions, build one snapshot per set with `QueryFacts.from_predicates`, as in the example above.

**Errors.** Literals and coefficients must fit in `[-(2**63 - 1), 2**63 - 1]`. An operation that needs a literal
outside this range or exceeds the expression depth limit raises `OverflowError`. For example, `SymInt(2**63)`
raises `OverflowError`. The same integer does not convert implicitly to `SymInt`, so `x + 2**63` raises `TypeError`.

Parse failures, invalid symbol names and invalid `SymEnv` predicates raise `ValueError`. Text that needs an integer
outside that range or exceeds the expression depth limit is a parse failure. Sort mismatches raise
`musym.errors.SortError`. Exact evaluation and substitution raise `musym.errors.EvaluationError` for undefined or
non-integer results. `evaluate_exact()` also raises it if the expression still contains free symbols. Calling
`Tribool.value()` on an indeterminate result raises `RuntimeError`.

**Copying.** `SymInt`, `SymPredicate`, `Tribool`, `QueryFacts` and `ReasoningPolicy` support `copy`, `deepcopy` and
`pickle`. You can therefore send these values to another process. All three operations use the text of each
expression or predicate. Like `str(value)`, they raise `ValueError` if that text exceeds `2**28` bytes (256 MiB).

## Reasoning effort and caches

Most callers can omit the `policy` argument to `simplify`, `prove`, `equivalent_to` and `range_of`. Use
`musym.reasoning_policy` to override the policy these calls inherit on the current thread.

```python
low = musym.ReasoningPolicy(musym.ReasoningEffort.Low)
with musym.reasoning_policy(low):
    (n.round_up(128) >= n).prove(QueryFacts.from_predicates([n >= 1]))
```

Exit a `reasoning_policy` block on the thread that entered it. You can reuse the context manager after its `with`
statement exits. Re-entering it before then raises `RuntimeError`, even on another thread.

The active policy belongs to the thread. `asyncio` tasks and generators that interleave on one thread see each other's
policies. Exiting a block also ends the blocks entered after it on that thread. Pass `policy` explicitly to each query
in such code.

Call `musym.select_default_reasoning_effort` at startup if you want a lower process default than `High`. Selecting or
reading the default fixes it for the lifetime of the process. Entering a `reasoning_policy` block also fixes the
default. Selecting a different default afterwards raises `RuntimeError`.

Reasoning calls that take a `QueryFacts` snapshot release the global interpreter lock. They can run in parallel
on several threads, even with shared expressions and snapshots. Calls that take a `SymEnv` hold the lock.

When Python reclaims a wrapper object, the expression or fact set it refers to stays interned for the lifetime
of the process. The answer tables have no size cap. `musym.clear_reasoning_caches()` empties them without
releasing interned expressions or fact sets. See
[Memory and lifetime](https://github.com/tensordyne-ai/musym#memory-and-lifetime).

## Tests

Install the package and pytest, then run this command from the musym source directory.

```sh
python -m pytest python/tests
```

## Using musym in your own Python extension

If your C++ library uses musym, its Python extension can accept and return `musym.SymInt` objects without defining
its own bindings for `SymInt`. For example, a shape inference library can take symbolic dimensions created in
Python, compute output dimensions in C++ and return the resulting expressions to Python.

The package installs `libmusym` alongside `musym._musym`. All modules in a process that load that shared library share
one expression context and one set of reasoning caches.

Extensions that accept or return musym values must meet these requirements.

- Compile against the headers from the musym source tree matching the installed package version (the wheel does not
  bundle C++ headers).
- Link against the installed package's `libmusym` and set the runtime search path so the dynamic loader finds that
  same library (`libmusym.so.<major>.<minor>` on Linux).
- Link your extension directly to any other libraries it uses, such as ISL or `fmt`. Do not rely on `libmusym` to
  provide their symbols.
- Build with nanobind's `NB_DOMAIN musym` and `STABLE_ABI`, using the nanobind version in `pyproject.toml` and a
  compiler with a compatible C++ standard library ABI, so that your module shares `musym._musym`'s type registry.
- Import `musym` before importing your extension so the musym types are registered first.

The integration test in `python/tests/extension` shows how to do this. Its `twice` function takes a `SymInt` from
Python, adds it to itself in C++ and returns the result to Python.

The standard `pytest` run skips this test because it requires a separate build. You need CMake 3.26 or later, a
C++23 compiler, the CPython development headers and the `fmt` development files. Install `musym`, `pytest` and the
`nanobind` version listed in `pyproject.toml`, then build and run the test from the matching musym source checkout.

```sh
cmake -S python/tests/extension -B build/extension -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build/extension
PYTHONPATH=build/extension python -m pytest python/tests/extension/extension_test.py
```
