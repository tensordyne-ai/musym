# Benchmarking musym

How much can a symbolic reasoning library establish, and how long does it take?

Measuring either in isolation is rather easy. A library that answers “I don’t know” to every question
can be made very fast indeed.

We ask musym the same questions at [Low, Medium and High effort](../README.md#reasoning-effort).
We also ask Halide’s simplifier, PyTorch’s `ShapeEnv`, TVM’s arithmetic analyser and Z3. We run TVM
twice, once with its defaults and once with all four extensions and Z3. That gives us eight engines.

[Detailed results](RESULTS.md) · [Reproduce the comparison](RESULTS.md#reproducing-the-results) ·
[Try musym on one corpus](#running)

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="figures/pareto-narrow-dark.svg">
    <source media="(max-width: 600px)" srcset="figures/pareto-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="figures/pareto-dark.svg">
    <img alt="Across five projects, musym Low, Medium, High and Z3 form the frontier in order of increasing strength and time. Halide, TVM, PyTorch and TVM with Z3 lie below it." src="figures/pareto-light.svg">
  </picture>
</p>

<p align="center">
  <i>How often each engine matches the best known answer, against its total time relative to musym High.
  Up is stronger, left is faster. The solid dot shows call time and the hollow one full time.
  Z3 uses the same time for both. Its dots differ because musym High’s two times differ.</i>
</p>

## Where the questions come from

We designed musym for Tensordyne’s compilers. Their queries guided much of the redesign and optimisation
of the library, but we can’t publish them. For a comparison you can reproduce, we turned to other projects.

### Ported corpora

| Source | Queries | What they exercise |
| --- | ---: | --- |
| [XLA](CORPORA.md#xla-tests) | 216 | Indexing maps and symbolic expressions |
| [tinygrad](CORPORA.md#tinygrad-tests) | 944 | Symbolic arithmetic, bounds and gated indices |
| [TVM](CORPORA.md#tvm-tests) | 1,252 | Arithmetic analysis |
| [Halide](CORPORA.md#halide-tests) | 4,634 | Simplification, bounds and [rewrite rules](CORPORA.md#halide-rules-and-halide-rule-instances) |
| [JAX](CORPORA.md#jax-tests) | 318 | Shape polymorphism |
| **Total** | **7,364** | |

Each project contributes one corpus of tests. Halide contributes two more. For these,
we took rewrite rules straight from the simplifier. Can an engine prove a rule for all values of its
constants at once? Can it prove it when given particular constants, as the simplifier would be?
The first asks us to verify a rule, the second to recognise an instance of it.

One test can give us several queries. If a test expects `min(n, 4)` to simplify to `4` when `n >= 4`,
we can ask both “are these equal?” and “what does this simplify to?” An engine may manage one and
miss the other. The [corpus reference](CORPORA.md) gives the revisions, translation rules and skipped cases.

These ports came later in musym’s development. They exposed gaps in our reasoning and we’ve closed
some of them. Our own workloads continued to constrain what we could afford, both in time and in
answers we might lose. We also use two generated corpora to guide development. We left them out of
the figure because we designed those questions ourselves.

## Strength and cost

### What counts as an answer?

Suppose we know that `n` is an integer between 4 and 14 inclusive. Here are four questions and three
imaginary engines. Assume that the referee has validated every claim and that the source project has
no better answer.

| Question | A | B | C |
| --- | --- | --- | --- |
| Is `n > 0`? | True | True | Indeterminate |
| What is the range of `n - 4`? | [0, 10] | [0, 12] | [0, 10] |
| Simplify `min(n, 4)` | 4 | 4 | `min(n, 4)` |
| Is `n == 7`? | Indeterminate | Indeterminate | Indeterminate |
| **Strength** | **3/3** | **2/3** | **1/3** |

Nobody made a mistake. B’s upper bound of 12 is perfectly sound. It just won’t help you prove that
an array of 11 elements is large enough to index with `n - 4`.

A query is **informative** if at least one validated answer settles a comparison either way, gives a
finite bound or simplifies an expression to a literal. **Strength** is the fraction of informative
queries on which an engine matches the best known answer. Here the last question drops out. Both
`n = 7` and `n = 8` satisfy the facts. The time spent trying still counts.

For a range we take the tightest lower and upper bounds anyone established. If one engine gives
`[0, 12]` and another `[-1, 10]`, the target is `[0, 10]` and neither scores. Missing by one is enough.
For simplification we count only literal results. We know how to recognise a constant, but whether
`2*(i + j)` is more useful than `2*i + 2*j` rather depends on what you intend to do next.

### Who checks?

A [referee](TOOLS.md#referee) asks Z3 whether each claim holds wherever the facts hold and the
query is defined. A simplified expression must also be defined there. We check the expectations
we translated from the original tests and rules in just the same way. They can set the target,
even on a question none of the eight engines answers. They receive no score of their own.

A confirmed counterexample makes an answer invalid. We discard it and count it separately.
An inconclusive verdict, for instance when the referee runs out of time, earns no credit either.
The report counts such potentially scoring claims as unvalidated. If they were the only answers,
the question drops out of the denominator. A missing verdict on a potentially scoring claim stops
the comparison. Conflicting validated truth values or literals earn nobody credit.

### How long did it take?

**Call time** measures the calls that answer a query. For musym it includes reasoning and preparing each
distinct list of facts on first use. For Halide, PyTorch and TVM we time a selected call or proof
step, even when the adapter made several calls to arrive at the answer.

**Full time** adds parsing and building the expressions for musym. For Halide, PyTorch and TVM it
adds fact encoding and the other calls used to answer the query. Translating the query into those
libraries’ expressions is outside both timers. Z3 has one measurement for both, including asserting
the facts and all solver calls, excluding translation. No engine pays for printing.

We take the fastest of three passes for each query and each shared setup separately. We add up
the recorded times for every distinct query, including failed attempts. A query PyTorch
cannot even translate can therefore cost zero, whereas Z3 pays for a range search even when it fails
to find a literal. We charge a timeout at its deadline. Shared setup counts once. We allow reuse
between queries, and also run musym separately with its reasoning caches cleared before each query.
The [pairwise report](TOOLS.md#report) answers a different question by timing only queries both engines answered.

### Combining the corpora

For each corpus we divide total call time by musym High’s call time and total full time by High’s
full time. A ratio of 2 means twice as long. We average strengths arithmetically and each set of
time ratios geometrically, so a factor of two in either direction cancels its reciprocal.

Pooling queries would give Halide more than half the weight simply because we could translate
more cases. Instead each project gets a fifth of the weight, split equally among its corpora. Each of
Halide’s three therefore gets a fifteenth. We add counts without weighting them.

An engine **dominates** another if it is at least as strong, takes no longer by either measure and
improves on at least one of the three measures. We compare unrounded values. An engine with an
invalid claim in the corpora under consideration can neither dominate another nor appear on the
**Pareto frontier**. The frontier contains the remaining engines that nobody dominates.

## What the comparison can and cannot tell you

Z3 gets an advantage from also being the referee. It starts with the same encoding and resource
limit, so it settles nearly every proof that can earn credit. A proof only another engine can
find may disappear from the score altogether. The referee can retry an undecided claim with a
second encoding.

The best known bound may still be loose. Add an engine that finds tighter bounds and everyone
else’s strength can fall without a single answer changing. And we know these workloads well.
The [individual results](RESULTS.md#each-corpus) are worth a look before drawing conclusions from
the combined figure. Halide, for example, is on the frontier for some corpora.

The [adapters](ADAPTERS.md) matter too. musym normalises expressions as it builds them, before
the call timer starts. A compiler may already have the expressions, may share facts differently
or may ask the same question a thousand times. Neither timing tells you how much of a compilation
goes into answering these questions, let alone how much time a better answer might save later.

## Running

Try all three efforts on the 216 XLA queries. You’ll need the [musym build dependencies](../README.md#building-and-testing)
(including CMake, fmt and ISL), Catch2 3, Ninja, Git and Python 3.12 or later with `lzma` and pip.
From the directory containing `bench/`, in a Python virtual environment with network access, run

```sh
python -m pip install -e bench/python
python -m musym_bench corpora --corpora xla-tests
cmake -S bench -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/bench --target musym_bench
python -m musym_bench run build/bench/musym-bench build/results --corpora xla-tests
```

The Python package installs Z3 for the referee. This example needs no Halide, PyTorch or TVM.
It prints a Markdown report of differences and timings and writes answers and `summary.json` in
`build/results`. For the validated scores and the figure’s timing ratios, follow the
[full reproduction instructions](RESULTS.md#reproducing-the-results).

## Further experiments and documentation

- [Corpora](CORPORA.md) covers provenance, exclusions and how to add a port.
- [Adapters](ADAPTERS.md) describes the library calls, assumptions and timing boundaries.
- [Tools](TOOLS.md) covers the commands, [interactive report](TOOLS.md#interactive-report),
  determinism checks, recordings and file formats.

Two independent experiments ask different questions. Neither contributes to the figure.

- [SMT-COMP](smtlib/README.md) asks which integer satisfiability problems musym can decide.
- [SymEngine](symengine/README.md) asks how long it takes to construct and expand symbolic expressions.
