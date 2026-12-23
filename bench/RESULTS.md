# Benchmark results

These are the strength and query time of musym, Halide, TVM, PyTorch and Z3 on the seven
[ported corpora](CORPORA.md#ported-corpora), measured on 23 December 2026, before the 0.3.0 release.
[Strength and cost](README.md#strength-and-cost) defines the measures and the weights.

## All corpora combined

| | Strength | Call time | Full time | Dominated by |
|---|---:|---:|---:|---|
| musym Low | 84.5% | 0.17× | 0.33× | none: on the frontier |
| musym Medium | 94.0% | 0.33× | 0.46× | none: on the frontier |
| musym High | 97.2% | 1.00× | 1.00× | none: on the frontier |
| Halide | 78.3% | 0.30× | 1.37× | musym Low |
| TVM | 75.1% | 1.12× | 2.7× | musym Low, musym Medium, musym High, Halide |
| PyTorch | 56.5% | 8.0× | 26× | musym Low, musym Medium, musym High, Halide, TVM |
| TVM + Z3 | 94.0% | 16× | 21× | musym Medium, musym High |
| Z3 | 99.8% | 1,634× | 1,282× | none: on the frontier |

Times are relative to musym High, the default effort. Call time covers the library calls that answer a query. Full time
adds the setup and every other call. Z3 has one time for both, and its ratios differ only because musym High's times do.

- **Strength is not accuracy.** An engine that falls short gave a weaker answer or none. Z3 checked every claim and
  confirmed all of musym's: 5,527 at Low, 6,675 at Medium and 6,925 at High. It found no wrong claim by the other
  engines either, but could not parse 58 of Halide's simplified expressions, none of which could earn credit.
- **Choice of workloads.** We developed musym for Tensordyne's compilers, whose queries are not public. The ported
  corpora came later and revealed gaps in our reasoning. We have closed some of them, making sure that the changes
  also served our own workloads.
- **Z3 takes part and also referees,** which favours it. It could not settle 22 answers that the projects themselves
  expect, 21 of them in `halide-rules`. Queries that only those answers decide are left out.
- **The times are those of the benchmark's adapters.** A compiler that uses these libraries differently can see other
  ratios. One Z3 query ran into the limit of 60 s and counts as 60 s.
- **musym's caches do not explain the frontier.** With its reasoning caches cleared before every query, the call times
  of Low, Medium and High become 0.25×, 0.46× and 1.42×, and the same engines stay on the frontier of strength and call
  time. The benchmark does not measure full time without the caches.

## Each corpus

Strength is the share of informative queries. Bold marks the engines on the Pareto frontier of that corpus.

| Corpus | Queries | Informative | musym Low | musym Medium | musym High | Halide | TVM | PyTorch | TVM + Z3 | Z3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xla-tests` | 216 | 144 | **96.5%** | **100.0%** | 100.0% | **84.0%** | 84.0% | 56.9% | 91.7% | 100.0% |
| `tinygrad-tests` | 944 | 718 | **90.3%** | **96.7%** | **99.4%** | 71.0% | 83.3% | 70.5% | 96.5% | **100.0%** |
| `tvm-tests` | 1,252 | 899 | **77.8%** | **87.8%** | **95.8%** | 73.2% | 85.1% | 47.7% | **99.2%** | **99.8%** |
| `halide-tests` | 1,440 | 929 | **74.2%** | **94.7%** | **99.7%** | **96.4%** | 66.7% | 47.5% | 99.5% | **100.0%** |
| `halide-rules` | 1,709 | 1,688 | **52.0%** | **76.2%** | **78.4%** | **67.8%** | 30.2% | 32.1% | **89.2%** | **99.9%** |
| `halide-rule-instances` | 1,485 | 1,485 | **66.3%** | **93.3%** | **100.0%** | **91.8%** | 43.2% | 27.3% | 100.0% | 100.0% |
| `jax-tests` | 318 | 269 | **93.7%** | **97.4%** | **98.1%** | 78.1% | 76.6% | 71.7% | 86.2% | **99.3%** |

The combined frontier does not hold for every corpus. musym Low and Medium are on all seven, musym High on six, Z3 on
five, Halide on four and TVM + Z3 on two. musym is weakest on `halide-rules`, which states Halide's rewrite rules with
symbolic constants.

Call time and full time, relative to musym High on the same corpus:

| Corpus | musym Low | musym Medium | Halide | TVM | PyTorch | TVM + Z3 | Z3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `xla-tests` | 0.34×, 0.59× | 0.53×, 0.71× | 0.26×, 1.39× | 1.42×, 3.5× | 7.7×, 50× | 12×, 12× | 1,069×, 715× |
| `tinygrad-tests` | 0.21×, 0.40× | 0.37×, 0.52× | 0.59×, 2.9× | 1.54×, 3.4× | 7.6×, 28× | 19×, 28× | 2,383×, 1,818× |
| `tvm-tests` | 0.06×, 0.14× | 0.11×, 0.19× | 0.21×, 0.97× | 0.45×, 0.92× | 3.1×, 9.6× | 5.7×, 6.4× | 1,881×, 1,713× |
| `halide-tests` | 0.14×, 0.28× | 0.37×, 0.47× | 0.17×, 0.65× | 1.51×, 3.2× | 15×, 25× | 26×, 28× | 237×, 198× |
| `halide-rules` | 0.14×, 0.29× | 0.43×, 0.53× | 0.23×, 1.48× | 1.77×, 5.2× | 10×, 32× | 70×, 516× | 1,419×, 1,182× |
| `halide-rule-instances` | 0.16×, 0.33× | 0.49×, 0.59× | 0.25×, 1.06× | 2.6×, 6.0× | 19×, 35× | 58×, 61× | 162×, 130× |
| `jax-tests` | 0.21×, 0.39× | 0.43×, 0.56× | 0.33×, 1.21× | 0.94×, 2.7× | 12×, 32× | 17×, 21× | 6,398×, 4,984× |

## Where High spends its time

High runs the same core as Medium first and asks ISL only about what is left. Over the 7,364 queries, 5% account for 93%
of the call time that High takes beyond Medium, or for 86% with the reasoning caches cleared before every query.

## Environment

- **Machine:** Google Cloud VM with 22 cores of an Intel Xeon Platinum 8481C and no other heavy load.
- **Build:** Release, Clang 23.1.4, ISL 0.28 with `imath-32`.
- **Other libraries:** Halide 22.1.0, PyTorch 2.14.0 (CPU), TVM 0.27.0.post1 and Z3 5.4.1.
- **Timing:** every engine in turn on one pinned CPU, taking the fastest of three passes.
- **Repeat:** a second run of musym, TVM, PyTorch and TVM + Z3 gave the same answers and moved the combined ratios by
  less than 1%.

## Reproducing the results

Run these commands in Bash from the directory containing `bench/`, on Linux x86-64. [Running](TOOLS.md#running) lists
the build requirements. The commands also need Git, unzip and taskset. The Z3 answers take about ten minutes.

```sh
bench/setup_halide.sh ~/data/halide
pip install -e "bench/python[torch,tvm]"
python -m musym_bench corpora
cmake -S bench -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DMUSYM_HALIDE_DIR=$HOME/data/halide/halide
cmake --build build/bench

OUT=/tmp/bench
CORPORA="xla-tests tinygrad-tests tvm-tests halide-tests halide-rules halide-rule-instances jax-tests"

# Time the answerers on one CPU, one after the other. Without --jobs 1, Z3 would use several workers.
taskset -c 7 python -m musym_bench run build/bench/musym-bench $OUT --corpora $CORPORA --repeat 3 \
    --answerers musym-low musym-medium musym-high halide torch tvm tvm-z3 upstream
for corpus in $CORPORA; do
    taskset -c 7 python -m musym_bench.z3_answers $OUT/$corpus.tsv $OUT/$corpus.z3.answers --jobs 1 --repeat 3
    build/bench/musym-bench normalize $OUT/$corpus.z3.answers $OUT/$corpus.z3.normalized
done

# Check every claim, then compare the answerers.
for corpus in $CORPORA; do
    for answerer in musym-low musym-medium musym-high halide torch tvm tvm-z3 z3 upstream; do
        baseline=musym-high
        [ $answerer = musym-high ] && baseline=z3
        python -m musym_bench referee $OUT/$corpus.tsv $OUT/$corpus.{$baseline,$answerer}.normalized --every 1 \
            --jsonl $OUT/$corpus.$answerer.verdicts.jsonl
    done
done
python -m musym_bench pareto $OUT $(printf -- '--verdicts %s ' $OUT/*.verdicts.jsonl)
```
