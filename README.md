# musym

musym is a C++23 library for symbolic integer arithmetic, with [Python bindings](python/README.md). We designed it for
our own compilers at Tensordyne.

Take a loop over `n` elements in tiles of 128. Is the last tile full? You don't need to know `n` to say yes. Knowing
that it's a positive multiple of 128 will do.

From facts like these, musym simplifies expressions, proves comparisons and finds integer bounds. Sometimes the
best it can do is "I don't know". How often that happens depends, among other things, on
[how hard you let it try](#reasoning-effort).

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="bench/figures/pareto-narrow-dark.svg">
    <source media="(max-width: 600px)" srcset="bench/figures/pareto-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="bench/figures/pareto-dark.svg">
    <img alt="Plot of strength against time. musym Low, Medium and High match the best known answer to 84%, 94% and 97% of the questions. Together with Z3, which is over a thousand times slower than High, they form the Pareto frontier. Halide, TVM, PyTorch and TVM with Z3 lie below it." src="bench/figures/pareto-light.svg">
  </picture>
</p>

<p align="center">
  <i>How often each engine finds the best known answer, against the time it takes. Up is stronger, left is faster.
  The queries come from XLA, JAX, TVM, Halide and tinygrad, so you don't have to take our word for it.</i>
</p>

<p align="center">
  <a href="bench/README.md#strength-and-cost"><b>Methodology</b></a> ·
  <a href="bench/RESULTS.md"><b>Detailed results</b></a> ·
  <a href="bench/RESULTS.md#reproducing-the-results"><b>Reproduce it</b></a>
</p>

A proof at `Low` is worth just as much as a proof at `High`. You may get fewer of them.

musym has no opinion about your compiler, IR or framework. You supply the meaning of the symbols and the facts you
know about them.

It does, however, take it for granted that compilations end. It keeps expressions and fact sets for the lifetime of
the process and caches answers without a size limit. If your process is rather longer-lived, see
[Memory and lifetime](#memory-and-lifetime).

## Contents

- [Using musym](#using-musym)
- [Symbolic values](#symbolic-values)
- [Facts and scopes](#facts-and-scopes)
- [Reasoning APIs](#reasoning-apis)
- [Reasoning effort](#reasoning-effort)
- [Architecture](#architecture)
- [Building and testing](#building-and-testing)
- [Using musym in a CMake project](#using-musym-in-a-cmake-project)
- [Status and contributing](#status-and-contributing)
- [Why musym?](#why-musym)
- [License](#license)

## Using musym

Build expressions from `SymInt::symbol` and integer literals. Store scoped assumptions in a `SymEnv`, or pass an
immutable `QueryFacts` snapshot directly if you do not need a scope tree.

```cpp
#include <iostream>

#include <musym/QueryFacts.hpp>
#include <musym/RangeAnalysis.hpp>
#include <musym/SymEnv.hpp>
#include <musym/SymInt.hpp>
#include <musym/SymPredicate.hpp>

int main()
{
    using namespace musym;

    auto const N = SymInt::symbol("n");
    auto const I = SymInt::symbol("i");

    SymEnv Env;
    Env.addPredicate(N >= 1);
    Env.addPredicate(N <= 4096);

    // A child scope inherits its ancestors' facts and adds loop bounds for full 128-element tiles.
    auto const Loop = Env.createScope(Env.rootScope());
    Env.addPredicate(Loop, I >= 0);
    Env.addPredicate(Loop, I < divFloor(N, 128));

    auto const Tile     = min(128, N - 128 * I);
    auto const Width    = Tile.simplify(Loop);
    auto const InBounds = (128 * I + Tile <= N).prove(Loop);

    auto const Facts = Env.snapshot(Loop, I.freeSymbols());
    auto const Range = rangeOf(I, Facts);

    std::cout << "tile width:  " << Width.toString() << '\n';
    std::cout << "in bounds:   " << InBounds << '\n';
    if (Range.Lower && Range.Upper)
        std::cout << "i:           [" << *Range.Lower << ", " << *Range.Upper << "]\n";

    // Or query directly under an explicit fact snapshot without a SymEnv:
    auto const Padded = (roundUp(N, 128) >= N).prove(makeQueryFacts({ N >= 1 }));
    std::cout << "padded >= n: " << Padded << '\n';
}
```

The output is:

```text
tile width:  128
in bounds:   True
i:           [0, 31]
padded >= n: True
```

Use `simplify` (or `canonicalize`) to obtain an equivalent expression under the visible facts, and `prove` to
ask whether a comparison holds. The result of `prove` is a `Tribool`: `True` if the relation was proved, `False`
if its negation was proved, and `Indeterminate` otherwise.

**Failure to prove a predicate does not mean that the predicate is false.** For example, knowing that `n >= 1`
is not enough to establish either `n >= 128` or its negation. If a compiler needs to establish that a
transformation is safe, an indeterminate answer means that its safety has not been established, not that the
transformation is necessarily unsafe.

Range queries take a `QueryFacts` snapshot. The example uses `SymEnv::snapshot` to collect the visible facts
transitively relevant to `I`, and `makeQueryFacts` when the complete fact list is already available (or
`noFacts()` when there are no assumptions). You only need a `SymEnv` if you manage scoped facts.

Python bindings live in [`python`](python/README.md). The expression semantics, rounding rules, fact model and
reasoning effort levels described below apply to both C++ and Python, except that a Python `SymEnv` has a single scope.

## Symbolic values

Arithmetic on a `SymInt` produces another `SymInt`. Comparing symbolic integers with an operator (`==`, `!=`,
`<`, `<=`, `>`, `>=`) produces a `SymPredicate`. To test whether two expressions or predicates have the same
normalised structure, use `structurallyEqual` (`SymPredicate` has no `operator==`).

Integer division deserves particular care because different rounding rules produce different results. `SymInt`
does not provide `operator/` or `operator%`, so callers must choose the operation that matches their intended
semantics:

- `divFloor(a, b)`, `divCeil(a, b)` or `divTruncate(a, b)` for division rounding towards negative infinity,
  positive infinity or zero.
- `modulo(a, b)` for the remainder after division towards zero: `a - b * divTruncate(a, b)`.
- `moduloSize(a, b)` for the remainder after floor division: `a - b * divFloor(a, b)`, printed as `mod(a, b)`.
- `roundUp(a, b)` for `b * divCeil(a, b)`.
- `divExact(a, b)` for a division the caller knows to be exact (`std::expected<SymInt, EvaluationError>`).
  Static operands are checked; a symbolic dividend builds `exactdiv(a, b)`, defined only where `b` divides `a`.

A `SymInt` represents an expression from the [core](core/README.md). Its value is an integer wherever the
expression is defined. Division by zero is undefined, as is exact division with a nonzero remainder. For
example, `divExact(x, 2)` is defined only for even `x`.

Rewrites preserve the value of an expression where the original expression is defined, but may extend its
domain. For example, `divFloor(4 * s, s)` simplifies to `4` during construction, and
`2 * divExact(x, 2).value()` simplifies to `x`. Passing a literal zero divisor to `divFloor`, `divCeil`,
`divTruncate`, `modulo`, `moduloSize` or `roundUp` throws `std::domain_error`.

Literals and coefficients must fit in the symmetric `int64` range `[-INT64_MAX, INT64_MAX]`. An operation that
needs a literal outside this range, or an expression deeper than `core::MaxDepth`, throws `std::overflow_error`.

`isIntegerValued` checks structure without using facts: it returns `true` when the expression contains no exact
division, in which case it is defined wherever its divisors are nonzero.

`affineCoefficients(v, s)` extracts the exact rational slope and offset of `slope * s + offset` without
evaluating `v` at a point. Use `substitute` (or `substituteChecked`) to replace symbols with expressions
simultaneously, and `rename` to replace them with other symbols.

A `SymPredicate` represents a comparison with zero (`==`, `!=` or `<=`) or a Boolean constant (`alwaysTrue()`,
`alwaysFalse()`). Negating a predicate with `!` gives another predicate. To prove a conjunction, prove each
comparison separately: `SymPredicate` does not provide `&&` or `||`, but `Tribool` provides `!`, `&&` and `||`
under strong Kleene logic.

Use `SymInt::parse`, `SymPredicate::parse` and `toString` to read and write text syntax. The parser accepts both
the printer's named division calls (`"floordiv(x + 3, 8)"`) and rounding functions over divisions
(`"floor((x + 3)/8)"`). A `/` outside a rounding function denotes exact division.

Pass a `SymbolRenderer` to `toString` to supply custom spellings for symbols. For error messages, use
`toDiagnosticString`, which truncates expressions past 1 MiB rather than throwing `std::length_error` (as
`toString` does past 256 MiB).

To translate a value into another representation, such as code that evaluates it, inspect its normal-form tree
with `nodeOf` (`<musym/SymIntNode.hpp>`) and decompose comparisons with `comparisonOf` (`<musym/SymInt.hpp>`).

## Facts and scopes

musym reasons from facts supplied by the caller. Adding a predicate to a `SymEnv` makes it a premise for
subsequent reasoning rather than asking musym to prove it. Constant-true predicates are ignored. A predicate
that names no symbol and is false or undefined, such as `exactdiv(1, 2) <= 0`, throws `std::invalid_argument`.

A `SymEnv` (`<musym/SymEnv.hpp>`) stores facts in a tree of scopes. This allows a compiler, for example, to
express the additional facts known inside a loop or a conditional branch without affecting reasoning elsewhere
in the program.

A query from a `ScopeId` sees the facts registered in that scope and in all its ancestors. Reasoning itself
operates on an immutable `QueryFacts` snapshot of those facts.

`SymEnv::snapshot(Scope, Symbols)` collects visible facts about the query symbols and closes transitively over
other symbols those facts mention. `SymEnv::snapshot(Scope)` collects all facts in `Scope` and its ancestors.
Both return a `QueryFacts` snapshot that stays valid after the `SymEnv` changes.

`SymEnv::hasFactsAbout(Scope, Symbol)` reports whether any predicate visible from `Scope` names `Symbol`. It
does not report whether the symbol has been declared, because `SymEnv` records no symbol declarations.

`FactProvenance` groups the facts registered by one caller in a scope so they can be removed together with
`SymEnv::removeFactsOf`. This is useful when facts should expire with the compiler pass or object that
introduced them.

Use `QueryFacts` (`<musym/QueryFacts.hpp>`) directly when the complete fact set is already explicit and scope
lookup would add nothing. `makeQueryFacts` canonicalises and deduplicates the predicate list. The canonical
predicates determine snapshot equality and hashing. `QueryFacts::with` returns a new snapshot with additional
predicates merged in, and `noFacts()` returns a shared empty snapshot.

## Reasoning APIs

| Question | API | Header |
| --- | --- | --- |
| Produce a simpler equivalent expression | `SymInt::simplify`, `canonicalize` | `<musym/SymInt.hpp>`, `<musym/Canonicalize.hpp>` |
| Prove or disprove a predicate | `SymPredicate::prove`, `prove` | `<musym/SymPredicate.hpp>`, `<musym/Prove.hpp>` |
| Check whether facts have an integer solution | `isSatisfiable` | `<musym/Prove.hpp>` |
| Determine a sign | `signOf` | `<musym/Prove.hpp>` |
| Order two values | `partialOrder` | `<musym/Prove.hpp>` |
| Prove divisibility | `divides` | `<musym/Prove.hpp>` |
| Find the range of a value | `rangeOf` | `<musym/RangeAnalysis.hpp>` |
| Take a discrete forward difference | `forwardDifference` | `<musym/Difference.hpp>` |
| Inspect the normal-form tree or comparison | `nodeOf`, `comparisonOf` | `<musym/SymIntNode.hpp>`, `<musym/SymInt.hpp>` |
| Empty process-wide reasoning caches | `clearReasoningCaches` | `<musym/Canonicalize.hpp>` |

**Canonicalisation preserves value on the supplied fact domain.** It can substitute symbols that the facts pin
to a single value and simplify sign-dependent, min/max, rounding and modulo expressions.

**Proof returns a definite answer only when the active reasoning effort establishes it.** Unsupported or
undecided cases return `Indeterminate` rather than defaulting to `false` or `true`.

`partialOrder` returns `less`, `equivalent` or `greater` when the facts prove that strict order or equality, and
`unordered` otherwise. It is not a comparator for sorting, because `unordered` is not an equivalence relation.

`rangeOf` answers both bounds in one query as an `Interval`. A side is `std::nullopt` when the expression is
unbounded there, when reasoning cannot establish a finite bound or when range analysis detects contradictory
facts. An absent bound therefore does not necessarily mean that the expression is unbounded.

`forwardDifference` computes repeated discrete forward differences in a single symbol, with explicit step and
order. It is a finite difference, not symbolic differentiation.

### Contradictory facts

musym deliberately refuses to draw conclusions from facts it knows to be contradictory. When the core detects a
contradiction during fact preparation, `prove` returns `Indeterminate` for queries that depend on the facts,
`simplify` leaves its input unchanged, and range analysis provides neither bound. The ISL backend likewise
refuses to draw conclusions from an empty fact domain.

In classical logic, contradictory premises imply any proposition and its negation. A conventional entailment
check may therefore report a successful proof simply because the premises are unsatisfiable.

This is rarely what a compiler wants. Contradictory facts may indicate unreachable code, but they may also
indicate a bug in the way the compiler collected its assumptions. musym leaves that distinction to the caller
rather than using the contradiction to justify arbitrary transformations.

This is not a guarantee that every contradiction will be detected. The reasoning methods are incomplete, and a
query may be answered without examining the facts at all. A definite answer to a query does not establish that
its facts are consistent.

Use `isSatisfiable` when you need to reason about the facts themselves. It returns `False` when musym proves
that no integer assignment satisfies the facts, `True` for an empty fact set or when `High` effort finds a
sample assignment that satisfies every fact, and `Indeterminate` when neither result is established.

## Reasoning effort

Not every question warrants a call to an external solver. Many of the questions a compiler asks can be answered
cheaply, while others require considerably more work. musym starts with inexpensive reasoning and resorts to
more expensive methods when needed.

**Spending more effort should allow musym to answer more questions, not to answer them more correctly.** The
cheaper reasoning methods are designed to be sound but incomplete. A proof at `Low` is worth just as much as a
proof at `High`.

The available effort levels are:

- `Efforts::Low`: bounds over intervals, linear facts, congruences and one-step combinations.
- `Efforts::Medium`: adds Fourier–Motzkin projection and case splits when the `Low` bounds do not decide.
- `Efforts::High`: the built-in process default. The core runs at `Medium`. For quasi-affine questions that the
  core leaves undecided (and that sampled satisfying points or rays do not already settle), ISL runs exact
  Presburger reasoning within a per-query operation budget over the symbols of the predicates and the question.

`High` is the default because it pays only for the hard questions. In the
[benchmark](bench/RESULTS.md#where-high-spends-its-time), one query in twenty accounts for about nine tenths of the time
that it takes beyond `Medium`.

Even at `High` effort, musym may return an indeterminate answer. A question may fall outside the arithmetic that
ISL supports, or establishing an answer may require more work than the configured budget permits.

The effort belongs to `ReasoningPolicy`; query state stays inside the library's caches. Most callers can omit
the policy argument and inherit the active reasoning context.

Call `ReasoningPolicy::selectDefaultEffort` once at startup if your process prefers a lower default effort,
before any query reads the default. Different efforts can establish different facts or reach different canonical
forms, so the policy is part of a query's cache key.

Use `ScopedReasoningContext` to override the policy on the current thread and `captureCurrentReasoningContext`
(`<musym/ReasoningPolicy.hpp>`) to propagate that context across asynchronous tasks.

## Architecture

musym separates the representation of symbolic integer expressions from reasoning about them under facts. The
[core](core/README.md) provides the expression representation, normalisation and its own reasoning methods. The
library adds scoped facts, shared reasoning caches and integration with ISL.

The reasoning infrastructure is designed for workloads that ask many related questions. A compiler may, for
example, ask about the signs, divisibility and bounds of several expressions under the same set of assumptions.
Preparing the facts anew for each of those questions would waste work.

Every fact-dependent reasoning entry point goes through a prepared reasoner pool for its fact set.
`Reasoning.cpp` interns each `QueryFacts` snapshot, prepares `core::Reasoner` instances for it (evicting
least-recently-used prepared fact sets beyond a fixed capacity), and caches results in process-wide sharded
answer tables keyed by `(question kind, node, fact set, effort)`. Answers depend only on that key, so cache hits
match fresh computations.

```mermaid
flowchart TD
    ENV["SymEnv / ScopeId"] --> QF["QueryFacts"]
    API["simplify / prove / signOf / rangeOf"] --> R["Reasoning: answer tables"]
    QF --> R
    R --> P["PreparedFacts"]
    P --> CORE["core::Reasoner (Low, Medium)"]
    P --> PTS["FactPoints: samples & rays (High)"]
    PTS --> ISL["ISL Oracle (High)"]
    ISL --> BRIDGE["IslBridge"]
    BRIDGE --> TRANSLATE["IslTranslate: core forms to ISL"]
```

Queries sharing the same canonical predicates share a `PreparedFacts` entry. At `High` effort, if
`core::Reasoner` leaves a question undecided, `FactPoints` evaluates sampled satisfying points and rays to skip
ISL when a tighter answer is already ruled out.

Otherwise musym queries an ISL `Oracle` over the predicates' base symbol domain (or a cached extension that adds
the question's free symbols) using the expression simplified by the core under the facts.

`IslTranslate` lowers supported quasi-affine expressions to ISL, `IslBridge` manages per-oracle `isl_ctx`
instances and operation quotas, and `Print.cpp` formats values in the core's syntax.

### Memory and lifetime

**musym is designed for workloads with a bounded lifetime, such as a compilation.** It interns every expression
and every `QueryFacts` snapshot for the lifetime of the process, and its answer tables have no size cap. Memory
therefore grows with the number of distinct expressions, fact sets and questions.

`clearReasoningCaches()` empties the answer tables, scope snapshot memos and prepared reasoners and ISL oracles.
It does not release interned expressions or fact sets.

A long-running service that keeps building new expressions can use the [core](core/README.md) directly through
the same `musym::musym` target. Each `core::Context` owns its nodes and frees them when destroyed.

### Threading

**Expressions, predicates and `QueryFacts` snapshots can be shared across threads, and reasoning queries can run
concurrently.** musym handles synchronisation of its internal caches, so callers do not need to serialise
queries, even when they use the same fact snapshot.

A `SymEnv`, on the other hand, does no locking. Many threads may read it at once, but none may read or mutate it
while another thread mutates it. This also applies to reasoning queries that take a `ScopeId`. Queries using an
already captured `QueryFacts` snapshot do not access the `SymEnv` and may continue while it changes.

`ScopedReasoningContext` is thread-local: destroy guards in LIFO order on the creating thread, and wrap work for
another thread with `captureCurrentReasoningContext`.

### Source layout

Public C++ headers live in `lib/include/musym` and `core/include/musym/core`. Private headers live in `lib` and
`core`. Python bindings live in `python`, and the [benchmark](bench/README.md) in `bench`.

## Building and testing

Standalone builds require CMake 3.25 or later, `fmt`, `ISL` and a C++23 compiler targeting a 64-bit LP64 platform.
Use GCC 14+, Clang 19+ or Apple Clang 17+ (Xcode 16.3+). The compiler must support explicit object parameters and
`__int128`, and the standard library must provide `std::expected`. Building the tests also requires Catch2 3.

Run these commands from the musym source directory:

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release -j
```

On CMake older than 3.29, pass a job count to `-j` (for example, `-j $(nproc)` on Linux or `-j $(sysctl -n hw.ncpu)`
on macOS).

The `debug`, `release` and `asan` presets use Ninja, build in `build/<preset>` and treat compiler warnings as
errors. A plain configure such as `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` uses CMake's default
generator and the compiler's default flags.

musym looks for an `isl` CMake package (such as Conan's) before falling back to `pkg-config`. Pass
`-DMUSYM_BUILD_TESTS=OFF` to build without Catch2 or the test executables.

### Building ISL

When building ISL from source, configure it with its bundled integer backend: `./configure --with-int=imath-32`.

Distribution packages typically build ISL against GMP instead. Both backends produce the same answers, but
`imath-32` makes `High`-effort queries substantially faster and avoids adding an LGPL runtime dependency through
GMP.

### Running tests

`ctest` runs the library tests in `test/lib` and the [core tests](core/README.md) in `test/core`.

Each non-fuzz library test runs once with `high` and once with `medium` as the process default reasoning effort.
Use `-L` to filter by effort label or `-R` to match test names:

```sh
ctest --preset release -j -L medium
ctest --preset release -j -R "high: .*Canonicalization"
```

Fuzz tests are registered under `high` and check all efforts internally. Filter them by Catch2 tag labels
(`fuzz`, `fuzz-cases` or `fuzz-threads`).

To stress-test a change with a fresh seed under AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
cmake --preset asan
cmake --build --preset asan
MUSYM_FUZZ_SEED=$RANDOM MUSYM_FUZZ_CASES=10000 MUSYM_FUZZ_THREAD_CASES=200 \
  ctest --preset asan -j -L fuzz
```

On failure, the fuzz runner prints the environment variables needed to reproduce the failing case directly with
`build/asan/test/lib/musym-test`.

### Benchmark

[`bench`](bench/README.md) compares musym's answers and query times with Halide, PyTorch, TVM and Z3 on queries ported
from XLA, JAX, TVM, Halide and tinygrad, and on generated ones. It builds these corpora from the upstream projects and
checks the claims of every engine with Z3. [`RESULTS.md`](bench/RESULTS.md) holds the measurements.

### Python bindings

`pip install .` from the musym source directory builds and installs the Python package. It needs the dependencies of
the C++ build, CMake 3.26 or later and the CPython development headers. The [Python README](python/README.md) covers
installation and the Python tests.

## Using musym in a CMake project

Link against `musym::musym` either from an installed package or as a subproject. The target propagates the
public include directories (`musym/*` and `musym/core/*`), links `fmt::fmt` and requires C++23.

### Installed package

To consume an installed build via `find_package`:

```sh
cmake --install build/release --prefix <prefix>
```

```cmake
find_package(musym 0.3 REQUIRED)
target_link_libraries(my_target PRIVATE musym::musym)
```

Configure the consuming project with `-DCMAKE_PREFIX_PATH=<prefix>`. Before 1.0, musym uses `SameMinorVersion`
package compatibility, so the requested and installed minor versions must match.

The presets enable `CMAKE_INSTALL_RPATH_USE_LINK_PATH`, which records the directories of linked libraries in the
installed shared library's RPATH so it loads the same ISL build at runtime. These are absolute paths on the
build machine, so do not relocate such an installation to another machine. Use a plain configure without that
setting when packaging for relocation.

### Subproject

To build musym as a subproject with `add_subdirectory` or `FetchContent`:

```cmake
add_subdirectory(path/to/musym)
target_link_libraries(my_target PRIVATE musym::musym)
```

Subproject builds default `MUSYM_BUILD_TESTS` and `MUSYM_INSTALL` to `OFF` (set either option to `ON` to
override) and reuse an existing `fmt::fmt` target if the parent project already defines one.

`test/consumer` exercises both `find_package` and `add_subdirectory`.

## Status and contributing

musym is pre-1.0, so minor versions may break the API or ABI. The [changelog](CHANGELOG.md) records the changes
in each release.

Tensordyne develops musym and publishes this repository as a read-only mirror. Issues are welcome, although pull
requests cannot be merged here yet. See the [contributing guide](CONTRIBUTING.md) for what to include in a bug
report or proposal.

If you find a case where musym gives a wrong answer, takes an unreasonable amount of time or cannot establish an
answer that matters to your application, we would like to hear about it. The expression, the facts and the
reasoning effort are usually the most useful things to include in a report.

Report vulnerabilities privately through the [security policy](SECURITY.md).

Tensordyne's internal CI builds and tests musym on Linux with GCC 14 and Clang 19. It builds the Python package
with CPython 3.12 and tests it on CPython 3.12 to 3.14.

On macOS, musym builds and passes its tests with Apple Clang, but CI does not cover macOS.
musym does not support Windows because it requires a 64-bit `long` and `__int128`.

## Why musym?

The *sym* in musym (pronounced *MEW-sim*) is the unsurprising part. Both SymPy and SymEngine played a role in
the history of the library, before musym grew an arithmetic core of its own.

The *mu* takes us on a little detour through Douglas Hofstadter's *Gödel, Escher, Bach*.

In a Zen koan, a monk asks whether a dog has Buddha nature. The answer is *Mu*. Hofstadter interprets it as an
invitation to "unask the question", rather than answer yes or no.

Most of the time, musym's `Indeterminate` simply means "I don't know". When it discovers that the premises
themselves are contradictory, though, its refusal to give an answer comes rather close to Hofstadter's Mu.

The book also found its way into the [test suite](test/lib/HighEffortTest.cpp). In Hofstadter's MIU system, the
number of occurrences of `I` in any derivable string is never a multiple of three. musym verifies the invariant
used to establish that `MU` is not a theorem of the system.

**Gödel** makes an appearance in the implementation too. Presburger arithmetic, in which ISL reasons, is
decidable. Add unrestricted multiplication of integer variables and the general decision problem becomes
undecidable. This distinction is visible in [IslTranslate.cpp](lib/IslTranslate.cpp), where the translation to
ISL refuses products of symbolic factors.

**Escher** awaits a logo.

**Bach** nearly gave the library a different name. Among the candidates inspired by the Goldberg Variations was
*canone*, which, unfortunately, reminds an Italian not only of music but also of the rent and the television
licence fee. musym is only one sound away from *music* anyway.

And there is a curious local connection. The Mu koan appears in the *Gateless Gate*, compiled in the thirteenth
century by a monk known in Japanese as Mumon. Munich, home to musym's authors, owes its name to monks and has
one on its coat of arms.

Somehow, a detour through a thirteenth-century Zen koan brought us back to Munich.

## License

musym is licensed under the [Apache License 2.0](LICENSE).

Its dependencies carry their own licences: `fmt` and `ISL` (when built with IMath) use the MIT licence, and
`Catch2` (used only by the test suite) uses the Boost Software License 1.0. Linking against an ISL build
configured with GMP also introduces GMP's LGPL terms. [bench/corpora/THIRD_PARTY.md](bench/corpora/THIRD_PARTY.md) lists
the projects whose tests and rewrite rules the benchmark translates, and their licences.
