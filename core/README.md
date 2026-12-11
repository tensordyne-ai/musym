# musym core

`musym_core` constructs symbolic integer expressions and reasons about their values under assumptions. It
provides expression nodes, a text parser and printer, and a `Reasoner` that simplifies expressions, finds bounds,
and proves or disproves comparisons. Its public types and functions are in `musym::core`.

The core has no third-party library dependencies and builds with exceptions disabled (`-fno-exceptions`). The
musym library embeds the core and re-exports it. `SymInt` and `SymPredicate` store core expressions and
relations, and musym answers proof, canonicalization, range, and sign queries with the core's `Reasoner`. At
High effort, the Integer Set Library (ISL) answers what the core leaves undecided.

## Constructing expressions and asking queries

This example describes a loop that processes `n` elements in groups of 128. The facts state that `n` is between 1
and 4096 and that `i` is a valid group index. Link the example against the `musym` CMake target. It supplies the
core's public headers and links the copy of the core embedded in musym.

```cpp
#include <iostream>
#include <vector>

#include "musym/core/Expr.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"
#include "musym/core/Reasoner.hpp"
#include "musym/core/Relation.hpp"

int main()
{
    using namespace musym::core;

    Context Ctx;
    auto const N = symbol(Ctx, "n");
    auto const I = symbol(Ctx, "i");
    std::vector<RelationResult> Facts {
        relation(Comparisons::LessEqual, constant(Ctx, 1), N),
        relation(Comparisons::LessEqual, N, constant(Ctx, 4096)),
        relation(Comparisons::LessEqual, constant(Ctx, 0), I),
        relation(Comparisons::Less, I, ceilDiv(N, constant(Ctx, 128))),
    };
    Reasoner const R(Ctx, Facts);

    auto const Offset = add(scale(128, I), constant(Ctx, 127));
    auto const Proven = R.prove(relation(Comparisons::Less, Offset, add(N, constant(Ctx, 127))));
    std::cout << "offset < n + 127: " << Proven << '\n';

    auto const Bounds = R.range(I);
    if (Bounds.Lower && Bounds.Upper)
        std::cout << "i: [" << *Bounds.Lower << ", " << *Bounds.Upper << "]\n";

    auto const Parsed = parseExpr(Ctx, "mod(n - 1, 4096)");
    if (!Parsed)
    {
        std::cerr << Parsed.error().Detail << '\n';
        return 1;
    }
    std::cout << toString(R.simplify(*Parsed)) << '\n';
}
```

The output is:

```text
offset < n + 127: True
i: [0, 31]
n - 1
```

`prove` returns a `Tribool`: `True` means the comparison holds under the facts, `False` means its negation holds, and
`Indeterminate` means the reasoner could not decide. An `Interval` has inclusive integer bounds. If an endpoint is
missing, the reasoner found no finite bound on that side.

## Expression ownership and equality

A `Context` owns every node constructed in it. Construction **interns** nodes: when two constructions produce the
same normalized structure, the context stores one node and returns the same `Expr` handle. Comparing handles is
therefore a pointer comparison. This tests equality of normalized structure; it does not prove that arbitrary
expressions have the same mathematical value.

Expressions, relations, reasoners, and caches containing node addresses must not outlive their context. Operands
in one construction must belong to the same context. A symbol's name identifies it within a context, so callers
must give unrelated symbols different names. Use `clone` to copy an expression to another context.

Constructing expressions in one context is thread-safe. A `Reasoner` also accepts concurrent queries, but serializes
them with a mutex because queries populate its caches. Separate reasoners can answer queries in parallel, even when
they share a `Context`: its interner locks only the shard of the node being interned, and small literals take no
lock once interned.

## Integer arithmetic and construction failures

Every expression is integer-valued wherever it is defined. The division operations state how to obtain that integer:

| Constructor | Meaning |
| --- | --- |
| `floorDiv(a, b)` | Round `a / b` toward negative infinity |
| `ceilDiv(a, b)` | Round `a / b` toward positive infinity |
| `truncDiv(a, b)` | Round `a / b` toward zero |
| `mod(a, b)` | Floor remainder: `a - b * floorDiv(a, b)`, with the divisor's sign when nonzero |
| `exactDiv(a, b)` | Exact quotient, defined only when `b` divides `a` |

A zero divisor makes any of these operations undefined. Undefined arithmetic and failed construction are different:
the core can represent a division by zero, but cannot represent a literal or coefficient outside its storage range.
Rewrites preserve every value where the original expression is defined and may extend its domain. For example,
`2 * exactDiv(x, 2)` becomes `x`, which is also defined for odd `x`.

Literals and coefficients use `[-INT64_MAX, INT64_MAX]`, excluding `INT64_MIN`; constructors return a null `Expr` on
failure. See [Expr.hpp](include/musym/core/Expr.hpp) for overflow conditions, argument restrictions, depth limits,
null propagation, and non-null requirements.

## Normalization and text syntax

Constructors normalize expressions as they build them. Sums merge equal terms, products merge equal factors, and
`min` and `max` sort and deduplicate their arguments. The order is structural, with symbols ordered by name; it does
not depend on node addresses or construction order. Within the limits in `Expr.hpp`, permuting operands produces
the same node, rebuilding a node from its operands returns that node, and regrouping sums preserves their form.

Normalization does not provide one representation for every mathematical value. Product expansion has limits,
exact divisions can retain different forms depending on grouping, and some quotient/remainder rewrites require
all participating terms in a single `add` call. These exceptions and their numeric limits are listed in `Expr.hpp`.
Debug builds check each newly interned node against its kind's invariants.

`toString` prints expressions using names such as `floordiv(x + 3, 8)`. Parsing that text with `parseExpr` in the same
context returns the same node. The parser also accepts rounding functions applied to divisions, such as
`floor((1/8)*x) + mod(y, 4)`. A division outside a rounding function denotes exact division.

`toDiagnosticString` truncates each expression or sum after 1 MiB (`MaxPrintedLength`) and appends `<truncated>`.
Predicate diagnostics apply this limit separately to each side of a comparison. `toBoundedString` returns the full
text if it fits within the given limit, or `std::nullopt`.

`parseRelation` reads comparisons such as `i < n`. All symbols are integer-valued. Parse functions return
`std::expected` with a `ParseError` on failure. See [Errors.hpp](include/musym/core/Errors.hpp) for error kinds
and [Parse.cpp](Parse.cpp) for accepted function names.

## Reasoning under facts

A `Reasoner` prepares a fixed conjunction of facts at construction. Each answer applies wherever all the facts are
defined and true.

| Query | Result |
| --- | --- |
| `range` | An interval containing every possible value under the facts |
| `sign` | A sign classification, or `Signs::Indeterminate` |
| `prove` | A comparison's truth value, or `Indeterminate` |
| `simplify` | An equivalent expression under the facts, using the documented rewrite rules |
| `canonical` | A simplified expression, with additional attempts to find a single constant value |

Linear reasoning treats an expression as a constant plus a weighted sum of **atoms**, nodes it does not decompose,
such as symbols or `floordiv(n, 32)`. See [Reasoner.hpp](include/musym/core/Reasoner.hpp) for fact preparation and the
query algorithm.

Each query accepts an `Efforts` value:

- `Low` uses interval bounds, linear facts, congruences (remainder constraints), and one-step combinations of the
  queried expression with facts and atom definitions.
- `Medium`, the default, also uses Fourier–Motzkin elimination to project connected linear constraints onto the
  queried value. Integer tightening rounds constraints to exclude fractional values. Case splits run in `prove`,
  `range`, and `simplify`'s min/max pruning. They select a min/max argument or enumerate a floor quotient with a small
  finite range. `canonical` can use min/max case splits while simplifying. Its final search for a constant uses
  projection without further splits.

The reasoner is conservative: a bound may be wider than necessary, and a true or false comparison may remain
undecided. See [Reasoner.hpp](include/musym/core/Reasoner.hpp) for soundness, determinism, and simplification guarantees.

If preparation detects contradictory facts, `isContradictory()` is true and queries return no conclusion.
[Reasoner.hpp](include/musym/core/Reasoner.hpp) specifies each query's result and explains undetected contradictions.

### Limits on reasoning strength

- An intermediate sum that overflows signed 128 bits makes `add` return a null `Expr`. Construction can therefore
  succeed for one summand order and fail for another.
- Exact division absorbs its coefficient, including its sign. Consequently, `exactdiv(e, d)` and
  `exactdiv(-e, d)` are distinct atoms, and some equality facts do not yield a single-value range even for their
  original expression. `Expr.hpp` and `Reasoner.hpp` document the affected forms.
- Removing a redundant `min` or `max` argument can discard a bound attached to the original node. A `Medium` case
  split can therefore produce a weaker answer than `Low`. The same loss can occur at either effort when an added
  fact enables argument removal.
- Propagation stops after a fixed number of rounds in structural fact order. Projection stops beyond fixed limits
  on the number of atoms or on the number of constraints remaining after an elimination step. Renaming symbols or
  adding connected facts can therefore change which bounds the reasoner finds. Case splits also have limits on
  argument count and nesting depth.

[Reasoner.hpp](include/musym/core/Reasoner.hpp) describes the query algorithm and its guarantees in detail;
[Reasoner.cpp](Reasoner.cpp) defines the work limits.

## Design and source layout

[DESIGN.md](DESIGN.md) describes the source layout and tests, explains how construction and reasoning work, and records
why the core is built this way. Tests are in [../test/core](../test/core).

## Building and testing

The core requires a C++23 compiler with `__int128` support. The [musym build](../README.md#building-and-testing)
builds the core and its `musym-core-test` executable. To run individual tests, filter by name with CTest, for example
`ctest -R "Printed expressions"`.
