# Building expressions with SymEngine and musym

How long does it take to build the same expression in two libraries? For `(x + y + z + w)^n`, it depends
on whether you want the answer expanded. SymEngine can expand it explicitly. musym decides how far to
expand it during construction.

We reproduce the workloads of [SymEngine’s benchmark programs](https://github.com/symengine/symengine/tree/main/benchmarks)
in separate drivers for the two libraries. `python -m musym_bench.symengine` compares their times and
results. Most programs need operations outside musym’s scope (see [Selection](#selection)). This experiment
is independent of the [compiler queries](../README.md).

## Running

Run these commands from the directory containing `bench/`. Install the [musym build dependencies](../../README.md#building-and-testing)
and the Python tools with `python -m pip install -e bench/python` (Python 3.12 or later). See the
[pinned revision and source files](../corpora/THIRD_PARTY.md#symengine-comparison).

The example uses Git, Ninja, Clang and GMP development files on Linux. `--cpu` pins with `taskset`, and the drivers read their peak memory from `/proc`.
Build `bench/symengine/` separately. `setup_symengine.sh` builds SymEngine and its benchmark programs at a fixed
commit with the default options, including GMP integers and disabled thread safety. If musym's dependencies
provide only Debug configurations, add `"-DCMAKE_MAP_IMPORTED_CONFIG_RELEASE=Debug;Release"` to the CMake
command. CMake then tries Debug first and falls back to Release for SymEngine, which the script builds only
in Release mode.

```sh
bench/symengine/setup_symengine.sh ~/data/symengine-bench clang++ clang
cmake -S bench/symengine -B /tmp/se-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
  -DSymEngine_DIR=$HOME/data/symengine-bench/install/lib/cmake/symengine
cmake --build /tmp/se-build -j $(nproc)
python -m musym_bench.symengine run --musym-suite /tmp/se-build/musym-suite \
  --symengine-suite /tmp/se-build/symengine-suite --out /tmp/se-runs --runs 21 --cpu 7
python -m musym_bench.symengine crosscheck --upstream ~/data/symengine-bench/build/benchmarks --out /tmp/se-runs \
  --cpu 7
python -m musym_bench.symengine report --out /tmp/se-runs      # prints the Markdown report
```

Two drivers run one benchmark at one size per process and print one JSON object: `symengine-suite BENCHMARK [SIZE]`
and `musym-suite public|core BENCHMARK [SIZE]`. `public` uses `SymInt` arithmetic, `power` and `substitute`; `core`
uses `core::Expr` in one `core::Context`. The size defaults to the upstream value; `list` prints the benchmarks.

For each repetition, `run` measures each engine at the upstream size and at each size in the sweep. It rotates the
order of the engines between repetitions. Each measurement starts a fresh process because musym would otherwise reuse
expressions interned on a previous run. Every program runs with `LD_BIND_NOW=1`: lazy binding resolved each function of
`libmusym.so` on its first call, inside the timer, and more than doubled musym's `R3` and `R5` in a clang build. Use
`--cpu` to pin each run to one CPU. The `crosscheck` command records the
times from SymEngine's unmodified programs for comparison with `symengine-suite`; its `--cpu` pins them the same way.
Those programs truncate their times to whole milliseconds, or to whole microseconds per iteration for the matrix
programs, so the report gives each of their times and ratios as a range.
A run that fails, times out or prints no time is recorded without a time, and the report counts it. Neither command
replaces records already in `--out`.

## Measurement

Each driver builds the same operands as the upstream program before starting its `steady_clock` timer. SymEngine
times its explicit expansion step. musym normalises on construction, so its driver times the corresponding
constructor, for example `power(x + y + z + w, n)` for `expand((x + y + z + w)^n)`. The report gives the
median and range of the runs, and for the matrix loops, `R7` and `R7int` the time of the first iteration, which builds
every result for the first time.

Outside the timer, each driver records a fingerprint of its results: the number of summands, a nonzero constant
included, and each result's value modulo the prime 2^61 - 1 with every symbol at 1, at -1, and at a value in [2, 4] that
depends on its name. Reducing modulo the prime compares values that leave int64, such as `add1`'s. `expand6` also
records the summands of its square, which its result does not show: substituting `a0` collapses the square whether or
not it was expanded. The report classifies each benchmark and size in every run:
- **same:** equal summand counts, and equal values wherever both engines evaluate. Only these compare equal work, and a
  musym engine gets a ratio only when it is `same` in every run.
- **musym keeps a product:** equal values, fewer summands. musym's normal form keeps a product of sums whose expansion
  exceeds the core's budget (64 summands, 4096 summand pairs per step, exponent 4; `Expr.hpp`), while SymEngine
  expands it. The two engines computed different forms of the same value.
- **musym skips an expansion:** the same result, reached without expanding an intermediate that SymEngine expands.
- **musym has more summands, musym expands into more summands:** equal values, more summands in the result or in the
  intermediate: like terms that musym does not merge, or a kept product whose expansion would cancel terms.
- **VALUE MISMATCH, COUNT MISMATCH:** a wrong result in one engine.
- **FINGERPRINT MISMATCH:** the drivers record fingerprints of different shapes, such as a different number of values,
  because they were built at different commits.

A suffix `(k of n values unchecked)` counts the values SymEngine evaluates and a musym engine cannot: a division, a
remainder, `min`, `max` or `abs` has no value modulo the prime. No benchmark's result has one. When the two musym
engines get different verdicts, the report names each engine, a matching one as `same`.
When the runs of a benchmark and size differ, for example a wrong result or a failure in one run, the report lists each
verdict with its number of runs.

Each driver also reports its peak resident set size (`VmHWM`), and `musym-suite core` the number of interned nodes.

## Selection

| upstream program | ported | reason |
|---|---|---|
| `add1` | yes | |
| `expand1`, `expand2`; `bench.cpp`'s `expand1`, `expand2` | yes; equal work only at sizes in the expansion budget | At the upstream sizes musym keeps the power; `expand1`'s coefficients exceed int64 |
| `expand6` | yes; expands the square only up to N = 10 | Above, musym keeps the square a power and reaches the same result without expanding it |
| `symbench` R2, R3, R5, S1 | yes; S1 equal work only at sizes in the budget | R5 orders values with `core::compare` (core) and hashes them (public, which has no order); R2's integer arithmetic on `n` is int64 in musym |
| `symbench` R7 | at x = 2 (`R7int`) instead of 0.5 | musym has no non-integer values; `symengine-suite` runs both points |
| `matrix_add1/2`, `matrix_mul1/2` | yes, as loops over a row-major vector | musym has no matrix type; the loops are SymEngine's `add_dense_dense` and `mul_dense_dense` |
| `symbench` R1, R8, S2, S3, S3a; `expand3`, `expand6b`, `expand7`, `eval_double1`, `bench_eval_double`, `diff_cache`, `series*`, `symengine_bench`, `lwbench` | no | complex numbers, rationals, integers outside int64, symbolic exponents, `sin`/`cos`/`sqrt`/`log`, differentiation, series or floating-point evaluation |
| `expand2b` | no | times SymEngine's internal polynomial multiplication, not an expression API |
| `parsing`, `parsing_google` | no | the expressions contain `sin`, `/` and symbolic powers |
| `ntheorybench`, `visitor_*` | no | number theory and SymEngine's visitor dispatch |
| `*_ginac.cpp`, `*.m`, `*.mpl`, `*.nb` | no | the same workloads for other systems |

## Limitations

- The engines differ in what they guarantee. SymEngine is built without thread safety, its default; musym's interner
  is thread-safe and locks one shard per construction. SymEngine frees expressions by reference counting; musym keeps
  every interned expression until its context is destroyed, so memory grows with every distinct intermediate result.
- Benchmarks that repeat one operation, such as the matrix loops and `R7int`, rebuild the same results. musym finds
  each result interned after the first iteration; SymEngine allocates it again. Their means mostly measure that
  difference, so the report also gives the first iteration.
- `R2`'s recurrence rebuilds the same results too: it recurses on n - 1 and n - 2 without memoising, so at n = 15 it
  makes 1973 calls for 16 distinct polynomials. musym finds almost every construction interned; SymEngine expands
  each one again. The report has no first-iteration time for it.
- Each library builds with its own Release flags: SymEngine adds `-funroll-loops` to `-O3`, and neither aligns
  functions or loops. Code placement alone moved single musym workloads by 11% to 27%, so a ratio within that range
  does not rank the engines.
- musym's core has no substitution; `musym-suite core` substitutes with a walker of its own over `core::rebuilt`.
- Times below a few microseconds (`R3`, `R5`, the expansion budget's edge) are near the timer's and a cold process's
  resolution.
- `bench.cpp` uses Google Benchmark, which repeats the timed region in one process; the drivers run each size once per
  process instead.
