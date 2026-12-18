# musym core: design

The core normalizes integer expressions during construction and reasons about their values under explicit facts.
This document describes the implementation, the reasons for its design choices, and the measurements used to
compare alternatives. The [README](README.md) explains how to use the library.

[Expr.hpp](include/musym/core/Expr.hpp) defines the normal form, ownership rules, and construction failures.
[Reasoner.hpp](include/musym/core/Reasoner.hpp) defines the query algorithms and their guarantees. Those headers
specify the contracts; the explanations below describe how the implementation maintains them.

Names of functions, limits and tests point into the code. Their values, and the complete lists of members and helper
headers, live there.

## Design overview

- Constructors normalize nodes before interning them. Interning stores one node per normalized structure within a
  context, so equal `Expr` handles identify the same structure.
- Terms are ordered by structure, including symbol names, rather than node addresses. Construction order and thread
  scheduling therefore do not determine the normal form.
- Literals and coefficients use a symmetric int64 range. Constructors report failure with a null `Expr`; the core
  builds without exceptions and has no third-party library dependencies.
- A `Reasoner` prepares a fixed set of facts. Each query's `Efforts` value selects the available reasoning methods.
- Work limits apply to fact preparation, individual queries, or rewrite chains. They do not depend on earlier
  queries, so answers depend on the fact set, query, and effort.
- Caches persist across queries and store results that a fresh computation would produce. A mutex per reasoner
  protects shared query state.

## Source layout

| Files | Purpose |
| --- | --- |
| `include/musym/core/Expr.hpp`, `Expr.cpp` | Context ownership, expression nodes, constructors, and normalization |
| `include/musym/core/Kinds.hpp` | The node kinds |
| `include/musym/core/Relation.hpp`, `Relation.cpp` | Comparisons normalized to `e == 0`, `e != 0`, or `e <= 0` |
| `include/musym/core/Parse.hpp`, `Parse.cpp` | Expression, relation, and fact parsing |
| `include/musym/core/Errors.hpp` | Error types that fallible functions return |
| `include/musym/core/Print.hpp`, `Print.cpp` | Text output |
| `include/musym/core/Reasoner.hpp`, `Reasoner.cpp` | Fact preparation and reasoning queries |
| `include/musym/core/Tribool.hpp`, `Tribool.cpp` | Three-valued proof results: true, false, or indeterminate |
| `Internal.hpp` | Literal arithmetic and interval bounds shared by construction and reasoning |

Headers that declare only `detail` internals, such as checked arithmetic, are not listed; their header comments state
what they hold.

The reasoner depends on expressions and relations, not on parsing or printing. It never builds a node directly. It
calls the public constructors, so every expression it returns is in normal form and belongs to the reasoner's context.

## Construction

### From a constructor call to an interned node

Constructors check their operands and apply normalization rules before requesting an interned node. A rule can
return an existing operand or a literal instead of creating a composite node. When a new candidate is needed, the
context's interner looks for an existing node with the same normalized structure.

```mermaid
flowchart LR
    A[operands] --> B{null operand?}
    B -- yes --> N[null Expr]
    B -- no --> C[normalize: merge terms, apply rules in a loop]
    C --> D{normalization failed<br/>or invalid argument?}
    D -- yes --> N
    D -- no --> L{literal with<br/>a filled slot?}
    L -- yes --> G
    L -- no --> E[candidate Node:<br/>hash, depth, bounds,<br/>contained node kinds]
    E --> J{depth above MaxDepth?}
    J -- yes --> N
    J -- no --> F[Interner: hash shard:<br/>mutex, hash-set lookup]
    F -- found --> G[existing Expr]
    F -- new --> H[Debug: check invariants] --> I[stored Expr]
```

Construction separates normalization, identity, metadata, and storage:

- **Normalization** happens before interning, so the interner never stores a non-normal node. Debug builds call
  `violation()` on each new node and abort if it breaks its kind's invariants, listed in `Expr.hpp`.
- **Interning** uses hash sets of node pointers, with equality determined by the node's immediate contents. Its
  operands are already interned, so candidate comparison uses operand handles without traversing their subexpressions.
- **Node metadata** is computed once at construction: depth, a hash, structural bounds (`Node::bounds()`, the
  values the node can take without facts) and the set of kinds among its descendants (`hasKindWithin`, including the
  node itself). Later rules read this metadata without traversing the subexpressions.
- **Storage** is one `std::deque<Node>` per interner shard, owned by the context. Nodes never move and live until the
  context is destroyed.

### Structural order

Terms, factors and min/max arguments are sorted by `compare`: kind, then contents, with symbols ordered by name.
Node addresses identify nodes but do not determine the order of terms or reasoning steps. Structural order makes
normal forms independent of construction order, so answers do not depend on the number of threads, their scheduling,
or the run.

### Rewrites terminate

`add` applies its rules in a loop until none applies. Each rule decreases a well-founded order: an order with no
infinite descending sequence. The comparison considers the greatest operand depth, then the multiset of summand
depths, then the number of exact-division summands with a coefficient or a shared divisor. The comment above `add`
in `Expr.cpp` gives the termination argument and explains why inverse rewrites cannot form a cycle. Every new rule
must also decrease this order to rule out cycles.

### Failure is a null `Expr`

A constructor returns a null `Expr` when it cannot build the normal form. Null operands propagate through further
construction, so a caller can build a composition and check the result once. The conditions are listed at the top
of `Expr.hpp`. Undefined arithmetic and failed construction have different representations:

- **Undefined arithmetic** is representable: `floordiv(x, 0)` is a node. The semantics follow Multi-Level
  Intermediate Representation (MLIR) `arith` and PyTorch, so a rewrite may assume every divisor is nonzero.
- **Failed construction** returns a null handle. Causes include a literal outside `[-INT64_MAX, INT64_MAX]`, an
  invalid argument, or a node deeper than `MaxDepth`.

An optional rewrite that would overflow is skipped. This preserves the original expression when the proposed
simplification cannot be represented. The reasoner also skips derived facts or rewrites whose construction fails;
this can weaken an answer without invalidating it.

`MaxDepth` bounds expression depth for recursive and iterative traversals. At that depth, measured Release builds
used a quarter of the 512 KB stack available to a macOS secondary thread. The parser
also limits nesting and reports text deeper than `MaxDepth` as overflow.

## Reasoning

### Preparation

The `Reasoner` constructor prepares a fixed conjunction of facts as indexed linear constraints and atom intervals.
Queries reuse that prepared state. Preparation performs these steps:

1. **Normalize.** Constant true facts are dropped; a constant false fact marks the conjunction contradictory. A fact
   with a null value is dropped.
2. **Sort.** Facts are sorted structurally before applying work limits or duplicate checks. This makes the prepared
   state independent of fact order.
3. **Linearize.** An inequality becomes `constant + Σ coefficient·atom <= 0`; an equality becomes two inequalities.
   Disequalities are retained separately. An atom is a node the linear form does not decompose. `addFact` derives
   equivalent linear constraints from floor or ceiling divisions by literals, lower bounds on min, and upper bounds
   on max, up to `MaxDerivedPerFact` per fact.
4. **Collect congruences.** Supported equalities of the form `c·mod(e, d) + k == 0` constrain an atom's remainder
   modulo `d`, called its residue class. Extraction requires a positive literal modulus, an integral remainder in
   `[0, d)`, and a dividend of the form `atom + constant`. Classes for one atom are combined; if they have no common
   value, the conjunction is contradictory.
5. **Define symbols.** Process equalities containing a product in sorted order, stopping at `MaxDefinitions`
   definitions. Substitute earlier definitions into each equality. If the result is a nonzero literal equated to
   zero, the conjunction is contradictory. This check applies only to these equalities. If a product remains, choose
   the first symbol in structural order with coefficient 1 or -1 that occurs in no other term and has no definition.
   Solve for that symbol (`s == a*b` defines `s` as `a*b`) and substitute its definition into all earlier ones.
   If rebuilding a subexpression fails, it keeps its original form and may still contain a defined symbol.
6. **Index.** Facts are indexed by the atoms they contain, directly and nested inside operands.
7. **Propagate.** Atom intervals are narrowed from the linear facts until they stop changing, or for at most
   `MaxPropagationRounds` rounds. Each round visits the sorted facts, followed by facts derived during
   propagation in the order they were added.
8. **Restate.** For facts and disequalities containing a remainder, floor quotient or product, substitute fixed symbol
   values and rewrite remainders as `simplify` does. Append rewritten facts in the order of their source facts, merge
   rewritten disequalities into the sorted disequalities, and repeat step 7 so they can bound atoms in simplified
   queries. Repeat this step while step 7 fixes a further symbol; each repetition appends only rewritten facts that no
   earlier one appended.

Renaming symbols can change structural order and therefore the bounds reached within `MaxPropagationRounds` rounds.
Other work-limited steps, including connected-atom searches and projection, can also depend on that order. These
limits preserve independence from fact order and query history, but do not guarantee invariance under symbol renaming.

### Answering a query

Range, sign, and proof queries combine interval evaluation, linear facts, projection, and case splits. The diagram
shows how these methods relate; individual queries choose different stopping conditions. `Low` uses interval
evaluation and one-step combinations. `Medium` also permits projection and case splits.

As in fact preparation, a proof rewrites ceiling divisions by positive literals as floors where representable. If
expression construction then decides the relation, the proof returns that truth value.

```mermaid
flowchart LR
    Q[range, sign, or proof query] --> S[simplify at Low]
    Q -->|proof: construction decides it<br/>on its value form| R
    S --> E[evaluate:<br/>atom intervals,<br/>congruences]
    E --> C[combined:<br/>one step with each<br/>fact sharing an atom]
    C -->|Low, or sufficient bounds| R[answer]
    C -->|Medium, more bounds needed| P[projected:<br/>Fourier–Motzkin<br/>with integer tightening]
    C -->|proof whose value simplify changed,<br/>more bounds needed| G[evaluate and combined:<br/>the value before<br/>simplify]
    G -->|Low, or sufficient bounds| R
    G -->|Medium, more bounds needed| P
    P -->|more bounds needed| X[case splits:<br/>child reasoners]
    P -->|sufficient bounds| R
    X --> R
```

Projection and case splits reuse interval evaluation and one-step bounds:

- **`evaluate`** bounds an expression bottom-up from atom intervals, structural bounds and congruences.
- **`combined`** adds the multiple of one fact, or of one rounding atom's definition, that cancels a shared atom.
  If the expression contains both a defined symbol and a product, quotient or remainder, `combined` also bounds
  the expression after substituting definitions (its *definition form*) and intersects the two intervals.
  Under `s == a*b`, the definition form of `floordiv(s, a) - b` is 0. `combined` caches the result per node.
- **`projected`** collects the facts, definitions and intervals connected to the query and uses Fourier–Motzkin
  elimination to bound the queried value after eliminating the other variables. It first writes each term
  `c·mod(e, d)` of the value with a positive literal `d` as `c·e - c·d·floor(e/d)`, so that a multiple of `d` shows
  in the coefficients: `mod(3 + 3a, 4) + a - 3` becomes `4a - 4·floor((3 + 3a)/4)`. Each combined constraint is
  tightened to integers. A projection returns no bound if the collected atoms exceed `MaxProjectedAtoms`, or if the
  constraints exceed `MaxProjectedConstraints` after an elimination step. It is cached per value form.
- **Case splits** build a child `Reasoner` per case. A min/max case replaces the split node with the chosen argument
  in the facts and adds inequalities that make that argument the selected value. A floor case adds
  `floordiv(...) == k`. Children are cached in the parent by (split node, choice) and freed with it.

For proof, bounds are sufficient once they establish a truth value. Range analysis attempts to narrow an interval
until it identifies a single value or exhausts the available methods. `sign` classifies the interval returned by
range analysis. Proof can enumerate floor-quotient values when the relation itself contains a min or max; range
case splits select min/max arguments. When the bounds on the simplified value do not decide a proof, `combined` also
bounds the original expression. Some facts bound atoms that occur only in that original form.

`canonical` first calls `simplify` at the requested effort. Its final search for a constant uses bounds at that
effort without additional case splits, and only when the `Low` interval is at most `MaxCanonicalLowBoundsWidth`
wide. At `Medium`, the initial simplification can still use the min/max pruning splits described below.

### `simplify`

`simplify` walks the expression post-order, simplifies operands, rebuilds the node, and applies the rewrites listed
in `Reasoner.hpp`. Rebuilding runs the construction rules, which can create nodes the walk never visited. The
result is therefore simplified again, up to `MaxResimplifications` times along one chain. The limit exists only
for termination.

The simplifier bounds the rebuilt node using facts in their original form. For example, `p <= 4*a` simplifies
`min(t, 4*a + 4) - max(p, 4*a)` to `-4*a + min(t, 4*a + 4)`. The fact
`c <= min(t, 4*a + 4) - max(p, 4*a) - 1` still contains the original `max` term.

Like proof, the rule for a symbolic divisor also checks the input expression. It can reduce a floor quotient to 0
or a remainder to its dividend. For the input division, each bound can use the original or simplified form of each
operand because both forms have the same value wherever the facts hold and the operand is defined. The rule checks
the rebuilt division separately, using only its own operands. Construction can change the operands, for example by
cancelling the factor of 2 in `floordiv(2*x, 2*d)` to get `floordiv(x, d)`.

`simplify` uses interval evaluation and one-step combinations to apply local rewrites. Min/max pruning at `Medium`
requires additional processing. A comparison between two arguments that `Low` cannot decide goes to
`proveBySplitsAtLow`. This splits on a min or max in the difference and bounds each case at `Low`. It runs only when
the difference contains a min or max, and its results are cached per reasoner.

### State, caches and threads

A reasoner retains caches across queries because queries under one fact set share subexpressions and cases.
Clearing the caches after each query increased reasoning time by 14% to 31% in the measurements described under
[Design decisions](#design-decisions).

| Stored result | Key |
| --- | --- |
| `evaluate`'s and `combined`'s intervals, each with its preparation generation | node |
| `projected`'s interval and its preparation generation | value form |
| the simplified form and the re-simplification levels it needed, per effort | node |
| the value form, with ceiling divisions by positive literals expressed as floors when representable | node |
| `Medium` pruning's comparison results | node `X - Y` |
| child reasoners | (split node, choice) |

These caches follow three rules that keep answers independent of query history:

- **Cached results match fresh computations.** A simplified form records the re-simplification levels it needed. It
  is reused only when those levels fit within the caller's remaining `MaxResimplifications` budget. Incomplete
  results are not cached; a complete result is recomputed when the caller has too few levels remaining.
- **Node addresses do not order reasoning steps.** Cache lookups use node pointers as identities; the order in which
  entries are stored does not select a rewrite, constraint, or case.
- **Effort-specific results remain independent.** Simplified forms have separate caches per effort. A `Medium` query
  does not change a later `Low` answer, or the reverse.

A `std::mutex` per reasoner serializes the queries, because each one can write the caches. A child reasoner is
accessed only while its parent's mutex is held. In the measurements described under
[Design decisions](#design-decisions), sharing one locked reasoner was as fast as or faster than
using a separate reasoner per thread because threads could reuse previously constructed cases.

## Tests and invariants

Tests are in [../test/core](../test/core). `ExprTest.cpp` and `ReasonerTest.cpp` cover individual rules and regression
cases. `PropertyTest.cpp` generates expressions and fact sets, then checks normalization contracts and reasoning
answers against an independent evaluator at sampled integer assignments. These tests check definedness, operand
ordering, regrouping within the documented limits, text round trips, and independence from query order and cache
state.

The table connects each contract to its implementation and tests. When changing an implementation, keep its
corresponding tests passing and preserve the exceptions documented in the headers. Add a row for each new contract.

| Invariant | Enforced by | Tested by |
| --- | --- | --- |
| Each node satisfies its kind's invariants | constructors; `violation()` in Debug `intern()` | every test in Debug; property tests over generated trees |
| Construction keeps the value where the input is defined | constructors | `PropertyTest`: "Construction keeps the value wherever the input is defined" |
| Operand order does not change the node or its failure, except when intermediate sums overflow signed 128 bits | structural sort, 128-bit accumulation; exceptions in `Expr.hpp` | `PropertyTest`: "Normal forms and overflow do not depend on the order of ..." |
| Rebuilding a node returns it | constructors | `PropertyTest`: "Rebuilding a node from its own operands returns the node" |
| Inside an expansion, a product already kept in the context is not expanded again | `mul` returns the interned Mul, which exists only after expanding the same factors exceeded the limits | `ExprTest`: "Expanding a product reuses the kept products in its summands" |
| Printed text parses back to the same node | `Print.cpp`, `Parse.cpp` | `PropertyTest` and `ExprTest`: "Printed expressions ... parse back to themselves" |
| Literals stay in `[-INT64_MAX, INT64_MAX]` | checked arithmetic in `CheckedInt.hpp` | `ExprTest`: "The int64 range is symmetric: INT64_MIN overflows" |
| No node deeper than `MaxDepth` | constructors, parser | `ExprTest`: "A node deeper than MaxDepth is a null expression" |
| Answers hold wherever the facts hold | the query pipeline | `PropertyTest`: "Reasoner answers hold at every satisfying point within the coordinate limits", "Simplify and canonical preserve division values when facts simplify the operands" |
| A reasoner proves each of its facts when they are satisfiable, except an equation holding an exact division | preparation; the query pipeline | `PropertyTest`: "A reasoner proves each of its satisfiable facts at both efforts" |
| Answers do not depend on fact order, query order or caches | structural sort; cache rules | `PropertyTest`: "Reasoner answers do not depend on the query order, ..." |
| `simplify` and `canonical` are idempotent unless the re-simplification limit stops them early | repeated simplification, limited by `MaxResimplifications` | `PropertyTest`: "Simplify and canonical are idempotent" |
| `Low` is not stronger than `Medium`, except after min/max pruning | `Medium` keeps `Low`'s decisions | `PropertyTest`: "Generated queries preserve Low conclusions at Medium ..." |
| Contradictions detected during preparation yield no conclusion | a contradiction check at each query | `ReasonerTest`: "Contradictory facts decide nothing" |
| Concurrent queries to one reasoner return the same answers as sequential queries | the reasoner's mutex | `ReasonerTest`: "Threads asking one reasoner ..."; the suite under ThreadSanitizer |
| Equal nodes built on different threads in one context are one node | interner shards selected by hash, since equal nodes have equal hashes; literal slots filled under the shard's mutex with their node | `ExprTest`: "Threads build the same nodes in one context"; the suite under ThreadSanitizer |

For each generated fact set, the reasoning property test enumerates every satisfying integer assignment with each
coordinate in `[-CoordinateLimit, CoordinateLimit]`. It checks every generated query's answer at each of those
assignments.

## Design decisions

The measurements below come from replaying recorded query corpora, which are not part of the public repository.
Measurements used a single thread and a Release build unless a comparison explicitly concerns multiple threads. They
describe the replayed corpora at the time of each decision; they do not establish an application-wide speedup.

### Normal form at construction, interned

Normalizing each node during construction makes structural equality a pointer comparison and allows caches to use
nodes as keys.

### int64 literals, failure as a null `Expr`, no exceptions

Literals use `[-INT64_MAX, INT64_MAX]`; a construction that requires a value outside this range returns null. The
int64 representation follows MLIR's `AffineExpr`, and the failure result follows the `getChecked` convention of
returning a null type on failure. No overflow occurred in the five production-style corpora; seven fuzz queries
overflowed.

Using arbitrary-precision integers through `llvm::DynamicAPInt` would double the literal storage size and add a
dependency on `LLVMSupport`. Reporting failures through return values allows the core to build with exceptions
disabled (`-fno-exceptions`), as LLVM does. Replacing exceptions increased reasoning time by 1.6% in the reported
comparison, with the increase distributed across the implementation.

### Division is undefined at zero

A divisor of zero makes the expression undefined, so a rewrite may assume a symbolic divisor is nonzero:
`floordiv(s·k, s)` is `k`. This follows MLIR `arith`, LLVM, and PyTorch. The comparison also considered a
total-division model, as used in SMT-LIB, Lean, and Halide, where division remains defined at zero. Without assuming a
result for that case, 15% of the PyTorch corpus's canonical queries remained unsimplified until facts established a
nonzero divisor.

### A `Context` owns the nodes

A `Context` owns its nodes until destruction, as `MLIRContext` owns interned storage. A symbol's identity is its name
within that context. Reference counting each node increased reasoning time by 28% with atomic counts and 16.6%
with non-atomic counts. Non-atomic reference counting would not support concurrent access safely.

Context ownership also allows callers to release the nodes retained by a completed workload. In 50 rounds of fresh
workloads, context-owned nodes kept memory use at 37 MB; a process-wide interner grew to 1,443 MB. Callers can
retain selected expressions by cloning them into a fresh context before releasing all references to the old
context and destroying it.

### Interner shards and literal slots

A context's interner splits its nodes among a fixed number of shards by hash, each with its own mutex and hash set.
Equal nodes have equal hashes, so they use the same shard. Small literals also have lock-free slots: most questions
share them, so slots avoid repeated shard locking.

With one mutex per context, interning throughput stopped increasing at about four threads. Replaying recorded
musym questions on 30 threads that share fact sets was 2.6 times as fast as on one thread with one mutex, 9.0
times with the shards and 10.3 times with the literal slots as well. One thread is as fast as with one mutex (within
1.1%), and every answer is unchanged.

Sharding raises the fixed memory cost of a context: an empty context allocates tens of kilobytes instead of under
one, for the shards and their node storage. Sharding can also leave more unused capacity in partly filled deque
blocks. The musym library uses one process-wide context, so it pays this cost once; applications retaining many
small contexts may be more sensitive to it.

Consecutive nodes can be stored in different shards, so an expression's operands may no
longer be adjacent in memory. If either cost shows in a measurement, the alternative is one node store
behind its own mutex with sharded hash sets, which locks twice on every new node.

### Remainder and quotient recombine only within one `add`

`m·e - m·c·floordiv(e, c)` becomes `m·mod(e, c)` only when all participating summands occur in one `add` call. An
alternative expanded every remainder to its quotient form inside `add`, seeking a form independent of how terms
were regrouped. It made sums independent of grouping but caused 185 to 279 product-regrouping failures across
64 property-test seeds. It also increased reasoning time by 17%. The core retains the single-call rule and
documents its grouping limitation in `Expr.hpp`.

### An expansion reuses kept products

Expanding a product multiplies pairs of summands, and a summand can hold a kept product: a Mul whose expansion
exceeded the limits in `Expr.hpp`. Inside an expansion, `mul` returns the interned kept product instead of expanding
its factors again. A kept product is interned only after its expansion failed, in this context or in the one it was
cloned from, and the outcome depends on the factors alone, so normal forms are unchanged. Expanding every nested kept product again took time exponential in the nesting depth:
nesting `4·x·(e + 1)**4 + b + 1` nine times took 544 s, and a 154-byte parser input of that shape took 604 s. Both now
take under 0.05 s. A summand product not kept before is still expanded: a 108-byte parser input that divides fourth
powers of sums exactly builds 8751 distinct kept products and takes 5.2 s, down from over 120 s.

An alternative kept the sums of every summand product with a kept-product factor, without trying to expand it. It
changed normal forms: squaring `(x + y)·(y - 2222223)**4` raises the exponent of the second sum above 4, so the product
on its own expands `(x + y)**2`, while the summand product kept it. Its printed form then parsed back to a different
node. A budget of summand pairs per call would make a summand product's form depend on the enclosing call in the same
way.

### One `Reasoner` with selectable reasoning effort

An `Efforts` value selects reasoning methods per query while retaining one interface and cache owner. Splitting interval and
one-step reasoning from projection and case splits into two libraries would move about 475 lines. It would also
require an interface for a locked reasoning session with cached operations, without adding capabilities beyond the
existing effort selection.

An exact backend such as the Integer Set Library (ISL) would add a third-party dependency, and its C++ bindings use
exceptions. Both conflict with the core's dependency and build requirements. Exact provers therefore remain in
musym, where they can answer queries the core leaves undecided.

Disabling projection and case splits reduced reasoning time by 32% to 66% in the measured corpora, while weakening
0.18% to 0.63% of answers. A compiler needs both the lower-cost methods and the additional conclusions, so the core
provides both effort levels and defaults to `Medium`.

### Case reasoners are rebuilt from the facts

Each case constructs a fresh reasoner from its rewritten facts. A prototype that copied the parent's prepared state
built cases 20% faster, but increased total execution time by 4% to 47%. It retained the parent's facts about the
split min/max node, so queries in the child processed more facts. Min/max cases accounted for 88% to 97% of cases
in the measured corpora; these replace expressions within existing facts rather than merely add a constraint.

### `Medium` simplification removes min/max arguments using case splits

At `Medium`, `simplify` removes min/max arguments proved redundant by case splits. This reduced differences from
musym's ISL-backed canonical forms from 118 to zero on the compiler and model corpora. The first
implementation increased reasoning time by 37%. Restricting splits to argument differences containing a min or max,
caching comparison results per reasoner, and bounding each case at `Low` reduced that increase to 6.8%. Caching
`combined` per node then made `Medium` reasoning 1.7% faster than the version without pruning.

Pruning can make a `Medium` answer weaker than a `Low` answer if replacing the original min/max node loses a bound
attached to that node. Preserving both bounds increased wall-clock time by 1.3% to 2.6% in the comparison. The
measured corpora contained no case where `Low` was stronger. `Reasoner.hpp` documents this exception to the ordering
between effort levels.

### The final constant search in `canonical` excludes case splits

After simplification, `canonical`'s final bounds query searches for a single value without case splits. Splitting
there accounted for 61% to 69% of canonicalization time and rarely produced a literal. Removing those splits made
reasoning 23.6% faster, with identical answers on the five production-style corpora. In the fuzz corpus, 20
`canonical` queries return no literal where `range` finds a single value. The initial simplification step retains its
own effort-dependent min/max pruning.

### Preparation matches facts to simplified query atoms

Queries are simplified before bounds are evaluated, but facts originally kept their input forms. Bounds on a fact's
atoms could therefore fail to bound a simplified query. For example, `0 <= counter <= -1 + min(1, mod(n - m, 128))`
implies `mod(n - m, 128) >= 1`. With `n - m` in [0, 127], this also implies `n - m >= 1`, yet
`256*min(1, n - m)` stayed symbolic. Similarly, with `len = 1`, a fact containing
`floordiv(c + len, 128)` did not bound a query containing `floordiv(c + 1, 128)`. Case splits found these values,
and `range` at `Medium` still does. Code generation needs integer results from `canonical`, whose final search no longer
splits.

Preparation now adds rewritten facts (step 8). The following alternatives were measured on the compiler, end-to-end
test, and model corpora. Times are relative to the version without these alternatives:

| alternative | one reasoner per fact list | fresh reasoner per question | query scope |
| --- | ---: | ---: | --- |
| case splits in `canonical`'s final search | +33% to +39% | +22% to +29% | `canonical` at `Medium` |
| replace a min or max in `canonical` by a literal argument that projection proves selected | +6.0% to +6.7% | +2.7% to +3.6% | `canonical` at `Medium` |
| use projection to select literal min/max arguments in `simplify` | +13% to +14% | +10% to +12% | `simplify`, `canonical` at `Medium` |
| run `Low` `simplify` on facts containing remainders or floor quotients | +5.7% to +7.0% | +18% to +19% | every query, both efforts |
| substitute fixed symbols and determined remainders in those facts (chosen) | +1.7% to +3.4% | +6.6% to +8.0% | every query, both efforts |

The chosen rewrite changes no answer at `Medium` on the five production-style corpora. An expression with a constant
value can stay symbolic
when bounding a floor quotient needs a sum of fact bounds: in `min(a, a + b*floordiv(i + n - m, 128))` with positive
literals `a` and `b`, the quotient needs `i + n - m >= 0` from `0 <= i` and `0 <= n - m`, and `Low` interval
evaluation does not combine those bounds. The first timing column applies to callers that ask several questions per
prepared reasoner.

### Using product equalities to bound expressions

Linear facts relate `s` and `a*b` in `s == a*b` only as terms of a sum. In `floordiv(s, a)`, the whole quotient is
a single atom. The same applies to a remainder or another product containing `s`. At both effort levels,
`floordiv(s, a) == b` therefore remained undecided with or without a fact about the sign of `a`. Substituting
`a*b` for `s` lets the expression constructor decide the equality. One benchmark corpus contains 193 such queries.

Preparation records the definition (step 5). `combined` bounds both the original expression and its definition
form, so `floordiv(s, a)` keeps its canonical form. This decides all 193 queries at each effort level and 10
(`Low`) or 18 (`Medium`) in a second corpus. One example is `max((x*c0 + y)*c1, x*c2 + z) == max(y*c1, z) + x*c2`
under `c0*c1 == c2`. No other answer changes across the eleven corpora.

With retained caches, reasoning on the first corpus is 1.6% faster at `Medium` and 1.2% slower at `Low`.
On the second, it is 1.6% slower at `Medium` and 3.9% slower at `Low`. An undecided query involving a defined
symbol can require bounds on both forms. The other corpora stay within 1%.

The new bounds can fold a subexpression to a literal and lose information. For example, once `mod(s, a)` folds
to 0, the outer expression no longer implies `a != 0`. Under `s == c*d`, `c <= 0` and `d == 2*c`, the relation
`floordiv(mod(s, d), ceildiv(-1, d)) == d` is undecided with the definition and `False` without it.
Constructing `mod(c*d, d)` loses the same information. No answer weakens on the eleven corpora.

Three alternatives were compared:

- **Rewrite a quotient in `simplify`** when its definition form contains no division. This decides the same 193 proofs
  and gives `floordiv(s, a)` the canonical form `b`. It decides 2 instead of 18 proofs of the second corpus, because a
  product such as `c*s` keeps its form. It can also weaken an answer: `range` and `sign` bound only the simplified
  expression, which loses the interval that the operands, or a fact, give the atom `floordiv(s, a)`.
- **Derive `floordiv(s, a) == b` as a fact** for each factor of the product. A fact holds only where it is defined,
  so this fact requires `a != 0`, and 66 of the 193 fact lists do not bound `a` away from 0. The reasoner would also
  derive these facts even when no query contains a quotient.
- **Take every equality with a unit coefficient as a definition**, with or without a product. A prototype decided 4
  (`Low`) and 12 (`Medium`) more proofs in the second corpus and 5 of the fuzz corpus at `Low`. An example is
  `a*c == b*c + c` under `a == b + 1`. Equalities without a product are frequent: a quarter of the queries of the
  end-to-end test corpus have an equality fact that is not a remainder constraint, and none has one with a product.
  The prototype made `Low` reasoning 1% to 2% slower on the fuzz and end-to-end test corpora, so these equalities
  stay with the linear facts.

### Contradictory facts decide nothing

When preparation detects a contradiction, every query returns no conclusion. A caller that wants to evaluate
fact-independent identities or fall back to symbol bounds must choose that policy explicitly. No assignment
satisfies contradictory facts, so no execution reaches the scope they describe.

### Exact division has fewer normalization and reasoning rules

`exactdiv` has its own node kind, preserving the requirement that a quotient be exact. It absorbs its coefficient,
including its sign, which gives some values two normalized forms and prevents general regrouping of sums of exact
divisions. The production-style corpora interned zero to five `exactdiv` nodes each. With that limited use, the core
documents these restrictions instead of adding more rules.

## Extending the core

Construction, printing, parsing, and reasoning must agree on each node's meaning and normalized form. Use these
checklists when extending the core.

Adding a node kind:

1. Add the kind to `Kinds` in `Kinds.hpp`, list its invariants in `Expr.hpp`, and rebuild it in `rebuilt`. The
   library's `nodeOf` hands the kind to its callers, so a new kind changes the public API.
2. Implement its constructor and update `compare`, hashing, metadata, `violation()`, and `evaluate` in `Expr.cpp`. Add
   structural bounds in `Internal.hpp`.
3. Update `toString` in `Print.cpp` and accept the function name in `Parse.cpp`, preserving text round trips.
4. Extend the reference evaluator and generator in `PropertyTest.cpp`.
5. Update evaluation, congruence reasoning, and linear decomposition in `Reasoner.cpp`, or explicitly treat the new
   kind as an opaque atom.

Adding a construction rule:

1. Show that the rule decreases the termination order described above `add`, or calls constructors only on smaller
   inputs.
2. Update the invariants in `Expr.hpp` and the checks in `violation()` if the rule produces a new form.
3. Skip an optional simplification rule if it overflows; preserve the original expression instead of returning null.

Adding a reasoning work limit:

1. Define a named constant at the top of `Reasoner.cpp` and document the result when the limit is reached.
2. Apply the limit within fact preparation, an individual query, or a rewrite chain, in structural order. A limit
   based on query history or a process-wide counter makes answers depend on previous queries.

## Deferred decisions

These choices await measurements after integration with musym:

- **Exact reasoning backend:** retain ISL above the core, replace it with enumeration or Z3, or determine that
  `Medium` already answers the required queries without an exact backend.
- **Default effort for callers:** choose from workload measurements while preserving compiler results.
- **Context lifetime:** use one context for the process, or create a context per compilation
  stage and clone expressions that remain in use into the next context.
- **Node reclamation:** copy expressions still in use through `clone`, triggered by node count or stage boundaries.
