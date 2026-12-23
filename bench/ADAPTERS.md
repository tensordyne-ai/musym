# How we query each library

Run commands from the directory containing `bench/` after [building the tools](TOOLS.md#running).
Each adapter translates a query and its assumptions, asks the library and returns an answer in a
[common format](TOOLS.md#answers). [Strength and cost](README.md#strength-and-cost) explains how we score it.

## Answerers and timing

All timed answerers except Z3 support two timing modes. `--timing call` (the default) writes the measured time for the
calls that answer each query. `--timing full` writes a wider time, which each answerer below defines: musym and its
core add parsing, and the other libraries add encoding the facts and their other calls. For Halide, PyTorch and TVM,
both times describe the benchmark adapters. A compiler may reuse setup differently.

For musym and its core, full time includes parsing the query and its facts, which builds and normalises expressions.
Normally they measure parsing once when reading the corpus, so `--repeat` does not reduce this time.
With `--isolated`, the core instead times each fresh parse as part of that pass's full query time.

Queries with the same fact list can share three kinds of setup.

- `parse` records the time musym takes to parse the facts on the first query with that list. The core parses the
  facts separately for each query.
- `encode` records the time to encode the facts for Halide on the first query with that list that Halide can express.
- `prepare` records the time to call `makeQueryFacts`, build the core's reasoner, or build PyTorch's `ShapeEnv`
  or TVM's `Analyzer`. The first query that needs preparation includes that time. For PyTorch and TVM this is the
  first answered query.
  With `--compiles`, musym, its core and Halide discard these facts before each compile and prepare or encode them again
  on first use.

The [answer file](TOOLS.md#answers) records which query includes each setup time. This lets the report count each setup
once even when only a subset of queries is selected.

Isolated timings cannot be compared between the `musym-*` answerers and the `musym-core-*` ones. For each isolated
query, the core answerers parse into a fresh context and prepare a new reasoner. Both timing modes include
reasoner preparation, and only full timing includes the fresh parse. The `musym-*` answerers keep their interned
expressions.

## musym and its core

`musym-low`, `musym-medium` and `musym-high` use musym's public entry points at effort `Low`, `Medium` and
`High`: `canonicalize`, `prove`, `signOf` and `rangeOf`. Each selects its effort as the process default before it
parses the corpus, as a program that runs musym at one effort does. `High`, musym's default, also asks ISL. Their
reasoning caches carry state between queries. Timing includes reasoning and, for the first query with each distinct
fact list, canonicalising those facts with `makeQueryFacts`. An isolated answer clears the caches before timing and
canonicalises its own facts during timing.

`musym-core-low` and `musym-core-medium` ask musym's core directly at effort `Low` and `Medium`, without the
public API's fact preparation and answer caches. Comparing their times with `musym-low` and `musym-medium` shows
the cost of that layer. On the [benchmark corpora](CORPORA.md#corpus), each pair decides the same queries.
`run` and `bless` use the core answerers only when requested.
The core answerers prepare one reasoner per distinct fact list and include that time in its first query.
For `canon`, they call `Reasoner::canonical`.

## Z3

`python -m musym_bench.z3_answers CORPUS ANSWERS` uses the [referee’s](TOOLS.md#referee) initial
encoding and a fresh Z3 context per query. Earlier queries cannot affect the solver state.

- For `prove`, Z3 tries the relation and its negation within `--rlimit` (10,000,000 by default).
- For `range`, the optimiser proposes each bound. On a nonlinear objective a proposed bound can be wrong,
  so we ask the solver to prove it before accepting it. The range also determines `sign`.
- For `canon`, we return a literal if the range has one value and `!unsupported` otherwise.
  A Z3 error also gives `!unsupported`.

Both timings include every solver call and the assertions of the facts, up to two calls for a proof and
four for a range. Neither includes translation into Z3 terms or printing. The resource limit misses some
work, so we kill a query still running after `--deadline` seconds (default 60) and record `!timeout`
with the deadline as its time. Whether a query hits the deadline can depend on machine load.

`--jobs` defaults to one worker process per two CPUs. Using one per CPU doubled the time per query.

## Other answerers

- **`halide`:** Halide 22's simplifier and bounds inference, as a reference for a rewriting simplifier. It needs a build
  configured with `-DMUSYM_HALIDE_DIR`; see [Halide](#halide).
- **`torch`:** `python -m musym_bench.torch_answers CORPUS ANSWERS`, PyTorch's dynamic-shape reasoning
  (`ShapeEnv`); see [PyTorch](#pytorch).
- **`tvm`, `tvm-z3`:** `python -m musym_bench.tvm_answers CORPUS ANSWERS [--z3]`, [TVM](#tvm)'s arithmetic analyzer
  with default settings or with all extensions and built-in Z3.
- **`upstream`:** the answers a peer library expects, read from `corpora/<corpus>.upstream.xz`; only the
  ported corpora have them ([Ported corpora](CORPORA.md#ported-corpora)). Each answer's time is 0.

`run` runs the Python answerers (`--answerers musym-high z3 torch tvm`) like the others, with the same `--repeat`.

## Halide

```sh
bench/setup_halide.sh ~/data/halide                            # Halide's C++ library from its 22.1.0 wheel
cmake -S bench -B build/bench -DCMAKE_BUILD_TYPE=Release -DMUSYM_HALIDE_DIR=$HOME/data/halide/halide
cmake --build build/bench
python -m musym_bench run build/bench/musym-bench /tmp/bench --answerers musym-high musym-medium halide
```

The Halide adapter translates each query from SymEngine or core syntax into Halide IR without simplifying it. For each
distinct fact list it encodes the facts once, as substitutions, bounds, alignment information and assumptions.

- if an equality contains a symbol with unit coefficient, substitute for the first such symbol in name order;
- a fact that bounds one symbol linearly goes to the bounds scope of every call;
- one `mod(x, c) == r` per symbol goes to the alignment scope;
- every other fact is an assumption of `simplify`. A fact the simplifier reduces to true, an equality whose variable
  side occurs on its other side, and an equality between two variables that earlier facts already equate are dropped:
  the simplifier recurses forever on such an assumption, or on a cycle such as `x == y` and `y == x`. A fact `a != b`
  is passed as `!(a == b)`: the simplifier learns nothing from `a != b`. A fact Halide cannot express is dropped too;
- a fact `a < b` is passed as `a + 1 <= b`. Given `a < b` and the lower bound 1 for `b`, Halide 22.1's simplifier
  wrongly concludes `2 <= b`, even if nothing bounds `a`;
- an assumption that bounds a symbol by others, such as `i <= n - 1`, also gives `i` a symbolic end in a second bounds
  scope for `bounds_of_expr_in_scope`, as Halide's bounds inference does for loop variables.

The adapter answers each kind of query as follows.

- `prove`: `simplify` of the relation `a <= b`, then of its form `a - b <= 0`, each repeated once on a result that is
  not a literal. If neither folds, the bounds of `a - b` from `bounds_of_expr_in_scope` in each bounds scope, whose sign
  `simplify` decides;
- `range`: the tightest literal bounds of `bounds_of_expr_in_scope`, `find_constant_bounds` and
  `constant_integer_bounds`, on the query and on its simplified form. `constant_integer_bounds` clamps every
  subexpression to the limits of int64, so its bounds count only when no subexpression reaches those limits; the other
  two functions never clamp;
- `sign`: the sign of that range;
- `canon`: `simplify`, or the literal when the range has one value.

Its time covers one Halide call per query, or the step that decides a proof.

- `prove`: simplifying the form that decides, or taking and comparing the bounds that decide. When nothing decides, the
  first `simplify` call;
- `canon`: `simplify` of the query;
- `range`, `sign`: `find_constant_bounds` of the query.

Translating the query, encoding the facts, every other call above and printing are not timed. Its full time
(`--timing full`) covers every Halide call above. The first query of each fact list that Halide can express also pays
for encoding the facts, an `encode` entry in the [answer file](TOOLS.md#answers). Translating the query and printing are not
timed.

Two choices can weaken Halide’s answers.

- Each assumption gives a symbolic end to one symbol only, the first by name that no other end contains.
- No fact says that a divisor is nonzero. The range of `floor(y/y)` is `0,1`.

A query Halide cannot express, or with an exponent above 64, is
`!unsupported`. Halide's `/` and `%` are Euclidean, so floor division by a symbol becomes a `select` on its sign; a
canonical form that keeps the `select` is `!unsupported`, and one that keeps a Euclidean division by a symbol is
`!unrepresentable` after `normalize`. Set `MUSYM_HALIDE_DIR` to build the Halide answerer.

## PyTorch

`python -m musym_bench.torch_answers CORPUS ANSWERS` answers with PyTorch 2.14's dynamic-shape reasoning: one
`ShapeEnv` per distinct fact list, with one unbacked symbol per musym symbol, answers every query with those facts
in file order. It needs the package's `torch` extra.

The adapter encodes the facts in two steps.

- if an equality contains a symbol with unit coefficient, substitute for the first such symbol in name order;
- every other fact is a deferred runtime assert (`guard_or_defer_runtime_assert`, the path of `torch._check`), and the
  value ranges are refined from the asserts until they stop changing, for at most one round more than there are
  symbols.

`floor` and `ceiling` of a quotient become `FloorDiv(a, b)` and `-FloorDiv(-a, b)`, `mod` becomes `PythonMod`, and `min`
and `max` become torch's own `Min` and `Max`. The adapter answers each kind of query as follows.

- `prove`: `True` or `False` when `_maybe_evaluate_static`, the decision behind `statically_known_true`, folds the
  relation;
- `range`: the bounds of `bound_sympy`, rounded inward to integers;
- `sign`: the sign of that range;
- `canon`: `simplify`, or the literal when `bound_sympy` of that form has one value.

A query is `!unsupported` when it truncates a non-integer quotient, divides by a literal zero, has facts that fold to
false, or makes torch raise. Its time covers the one call that answers it: `_maybe_evaluate_static`, `bound_sympy` or
`simplify`. Building the `ShapeEnv` with the facts, translating the query, the `bound_sympy` that folds a canonical form
and printing are not timed. Its full time (`--timing full`) also covers that `bound_sympy`, and the first answered query
of each fact list pays for substituting the equalities and building the `ShapeEnv`. Each of the `--repeat` passes builds
a fresh `ShapeEnv` per distinct fact list across the corpus, even when the queries come from different compiles.
Neither time includes creating symbols absent from the facts. `--jobs` worker processes answer fact lists in
parallel. The default is one, since parallel workers slow down each query.

Substitution can hide a bound from PyTorch. Given `2*n == s + t`, `1 <= n <= 128`, `0 <= s <= 128`
and `0 <= t <= 128`, the answerer substitutes `2*n - t` for `s`. PyTorch reports `-126,256` for that expression
even though the facts bound `s` to `0,128`.

## TVM

`python -m musym_bench.tvm_answers CORPUS ANSWERS` uses TVM 0.27's arithmetic analyzer (`tvm.sym.Analyzer` from
the `apache-tvm` wheel). Install the [`tvm` extra](TOOLS.md#musym_bench) for both answerers.

- `tvm` uses TVM's arithmetic analyzer with its default settings. Compiler passes can enable additional reasoning.
- `tvm-z3` (`--z3`) enables all four extensions (`TransitivelyProveInequalities`, `ConvertBooleanToAndOfOrs`,
  `ApplyConstraintsToBooleanBranches` and `ComparisonOfProductAndSum`). If `can_prove` proves neither the relation
  nor its negation, the answerer retries at `ProofStrength.SYMBOLIC_BOUND`. This lets TVM use the
  wheel's built-in Z3. The resource limit per call (`--z3-rlimit`) defaults to 10,000, as in TVM. The `z3` answerer
  allows 10,000,000.

Each pass uses one `Analyzer` per distinct fact list, processing its queries in file order. `tvm-z3` asks Z3 on a
fresh `Analyzer` for each proof because Z3's answers depend on the analyzer's earlier queries.

Symbols use TVM's `int64` index type, while the queries are over unbounded integers. The two can differ when a value
leaves `int64`. The referee found no invalid claims from either answerer on the [benchmark corpora](CORPORA.md#corpus).

### Encoding facts

TVM recognises only certain forms of a fact. For example, it records no bound on `x` from `7 >= x` or `1 + x <= 8`,
and no residue of `t` from `0 == mod(t, 64)`. The answerer puts literals on the right and combines linear bounds on a
single symbol into the tightest `s >= c` and `s <= c`. When the bounds meet, it binds the symbol to that value.

For each equality, the answerer solves for the first symbol in name order that occurs once with coefficient `1` or
`-1`. It substitutes earlier solutions before solving the next equality.

The answerer keeps both the original and substituted facts as constraints (`Analyzer.constraint_scope`).
With just `0 <= s`, `s <= 128` and a binding for `s`, TVM can lose the proof of
`s <= 128`. Restating the bounds on the expression for `s` preserves that proof.

Bindings (`Analyzer.bind`) come last because TVM uses the bounds known for the expression at binding time.
Without `allow_override`, TVM raises if `mod(s, k) == c` already recorded a residue for `s`. The adapter therefore sets `allow_override`.

### Translating queries

TVM's `ceildiv` assumes a positive divisor, so the answerer uses `-floordiv(-a, b)` for `ceiling(a/b)` with either
sign of `b`. It translates `floor` and `truncate` of a quotient to `floordiv` and `truncdiv`, `mod` to `floormod`,
and `abs(a)` to `max(a, -a)`. Multiplying both sides of a comparison by their positive literal denominators
preserves the comparison. Floor division is exact for quotients guaranteed to be integers wherever defined.
These include `exactdiv`, a bound symbol's value and the entire expression in a `range`, `sign` or `canon` query.

| Query | Answer | Timed call (`--timing call`) |
| --- | --- | --- |
| `prove` | `True`, `False` or `Indeterminate` | Deciding `can_prove` call, or the first if none decides |
| `range` | Intersection of the bounds on the original and simplified expressions | `const_int_bound` on the original |
| `sign` | Sign of that range | `const_int_bound` on the original |
| `canon` | Simplified expression, or the literal if the range contains one value | `simplify` |

A proof of the relation gives `True`, a proof of its negation gives `False`, and otherwise the result is
`Indeterminate`. A comparison that folds to a truth value needs no analyzer call.

`--timing full` includes all analyzer calls for the answer. The first answered query for each fact list also
includes analyzer setup and fact encoding. A proof that asks Z3 includes the setup of its own `Analyzer`.
Across `--repeat` passes, the answerer takes the fastest call, full and setup times independently. An answer that
changes between passes is an error.
Neither mode times parsing, translating the query or printing the answer. `--jobs` distributes fact lists across
worker processes. The default is one because parallel workers slow down individual queries.

### Limitations

Rounding a fractional operand can change the answer. The answerer returns `!unsupported` if a query or fact
compares a potentially fractional quotient whose denominator is symbolic or passes a potentially fractional value
to `abs`, `mod`, `min` or `max`. Neither case occurs in the benchmark corpora. Integer operands such as `4/2`
and `exactdiv(x, 4)` are valid.

Other causes of `!unsupported` include a literal passed to TVM with magnitude above `2^63 - 1`, an exponent outside
`[-64, 64]`, division by a literal zero, facts that fold to false, a canonical form the answer syntax cannot
express, or a TVM exception.

The encoding understates TVM's results in two cases.

- The corpus syntax lacks TVM's truncating remainder `truncmod(a, b)` and uses `a - b*truncdiv(a, b)` instead.
  On `tvm-tests`, `tvm-z3` decides all 789 proofs TVM's tests expect but misses 2 literal folds and 3 ranges on
  these expressions.
- A bound between symbols such as `i <= n - 1` enters the analyzer only as a constraint. Given `x < y` and
  `y <= 10`, `tvm` leaves `x <= 9` open and `tvm-z3` proves it.

### Timeouts

The Z3 resource limit does not bound wall time, so `tvm-z3` answers in a child process with a wall-clock limit per
query. Each worker reuses its child because the first queries after a fork are slower.

The child sets an alarm for `--z3-deadline` seconds (default 60) before preparing the facts and resets it before each
query. The default action of `SIGALRM` kills the child even while Z3 is running. The pending query then gets
`!timeout` with the deadline as its time, and later passes skip it. A crash gives `!unsupported`. In either case a new
child continues with the remaining queries. A crash in `tvm` ends the command with an error.
