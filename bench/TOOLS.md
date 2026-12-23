# Benchmark tools

Use [musym-bench](#musym-bench) to answer one file or check determinism. The Python package
[musym_bench](#musym_bench) builds corpora, runs several engines and compares their answers.
See [Strength and cost](README.md#strength-and-cost) for the comparison.

[Markdown report](#report) · [Interactive report](#interactive-report) · [Pareto comparison](#pareto-comparison)
· [Referee](#referee) · [Expected answers](#expected-answers) · [Recording](#recording)
· [Corpus](#corpus) · [Answers](#answers)

## Running

Run the examples in Bash from the directory containing `bench/`. The standalone CMake build uses the
musym sources in the parent directory. Install [musym’s dependencies](../README.md#building-and-testing),
Catch2 3, Ninja, Git and Python 3.12 or later with pip and `lzma`. Install `xz` too, or CMake registers
only the unit tests. Use an active virtual environment for the Python commands.

The public repository omits the [corpora](CORPORA.md#corpus). Build them with `python -m musym_bench corpora` before
configuring CMake. It uses Git to fetch upstream tests and rewrite rules. After adding or removing corpora or expected
answers, rebuild before running `ctest` so CMake updates the test list.

```sh
pip install -e bench/python
python -m musym_bench corpora               # fetches upstream sources and builds the corpora
cmake -S bench -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/bench                   # builds the tool and unpacks corpora into the build tree
ctest --test-dir build/bench -j $(nproc)    # add -LE bench-large to skip large corpora
python -m musym_bench run build/bench/musym-bench /tmp/bench   # prints the report
python -m musym_bench referee /tmp/bench/tvm-tests.tsv /tmp/bench/tvm-tests.{musym-high,musym-medium}.normalized
```

## musym-bench

Pass one of the following commands to `build/bench/musym-bench`. For `ANSWERER`, choose `musym-low`,
`musym-medium`, `musym-high`, `musym-core-low`, `musym-core-medium` or `halide` (when built with Halide).

- **`answer ANSWERER CORPUS ANSWERS`** writes an answer to every query in file order and prints the time per query
  kind, with parsing timed separately.
- **`check CORPUS [--answerer ANSWERER]`** checks determinism and, when `--expected FILE` is given, expected answers.
  The default answerer is `musym-high`.
- **`normalize ANSWERS OUT`** rewrites canonical forms into the core's normal form so that forms equal under that
  normalisation compare equal as text.

By default, `answer` writes measured times to `ANSWERS`. Add `--full-answers FILE` to write full times to a separate
file from the same passes. Both files use the [answer format](#answers). To write only full times to `ANSWERS`,
use `--timing full` instead ([Answerers and timing](ADAPTERS.md#answerers-and-timing)).

`answer --repeat N` keeps each query's fastest call and full times and the fastest time for each shared setup.
These minima can come from different passes. Each file includes the relevant setup times in the first query
that uses them.
The command fails if answers or setup assignments change between passes. Each pass starts with cleared reasoning
state. Interned expressions survive between passes, so with `N` above 1 the fastest time can
come from a pass that reuses previously constructed expressions. `--isolated` answers each query without reasoning
state from earlier queries. `--compiles FILE` drops the reasoning state before each compile that `FILE` starts
([Recorded compiles](#recorded-compiles)).

`check` requires every answer to match its file-order answer. It repeats the queries in isolation, in shuffled orders
(`--shuffles N`, default 1), and from threads with separate orders (`--threads N`, default 4). With `--expected FILE`,
the file-order answers must also match the expected answers on the corresponding lines.

## musym_bench

Install `musym_bench` in editable mode so `python -m musym_bench` can find `corpora/` and `expected/` relative
to the source files from any working directory. The `torch` answerer needs the `torch` extra. Both `tvm` and
`tvm-z3` need the `tvm` extra, which installs the `apache-tvm` wheel.

```sh
pip install -e "bench/python[torch,tvm]" pytest
pytest bench/python/tests
```

Invoke each command with `python -m musym_bench`.
By default, `run`, `table` and `bless` use the known corpora in `corpora/`. Use `--corpora` to select a subset.

- **`corpora [--corpora NAME ...]`** rebuilds the [generated and ported corpora](CORPORA.md#corpus), verifies their
  SHA-256 digests and writes only missing files.
- **`generate {mlir,torch} OUT`** writes a generated corpus ([Corpus](CORPORA.md#corpus)).
- **`run TOOL OUT`** answers each corpus with each answerer (`--answerers`, default `musym-low musym-medium
  musym-high`; also `musym-core-low`, `musym-core-medium`, `halide`, `z3`, `torch`, `tvm`, `tvm-z3` and `upstream`;
  `--corpora`; `--repeat N`, default 3; `--invalid FILE`). C++, PyTorch and TVM answerers write measured and full times
  from the same passes to `OUT/<corpus>.<answerer>.answers` and `OUT/<corpus>.<answerer>.full.answers`. musym and
  its core also run separately with `--isolated` to measure queries without shared reasoning state. The runner
  normalises the answers and prints the [report](#report).
- **`table OUT`** prints the report again from the answers in `OUT`, and writes `summary.json`. Under `pairs`,
  `summary.json` holds every class count against the baseline, with the times of both answerers when both record
  times (`upstream` does not). It stores measured times under `nanoseconds` and comparable full times under
  `nanoseconds_full`. Under `isolated`, it holds the time of each musym answerer with its caches and isolated,
  over the queries both runs answered.
- **`compare BASELINE OTHER`** prints every class for two normalised answer files of one corpus.
- **`referee CORPUS BASELINE OTHER`** checks claims with Z3 ([Referee](#referee)); `--jsonl FILE` also writes each
  checked claim and its verdict.
- **`bless TOOL`** writes each answerer's answers for every corpus to `expected/` and prints the changes using the
  classes of `compare`. The default answerers are `musym-low`, `musym-medium` and `musym-high`.
- **`merge PREFIX OUT`** merges the files musym records with `MUSYM_RECORD=PREFIX` into one corpus
  ([Recording](#recording)).
- **`report OUT -o FILE`** writes a self-contained HTML report of the answers in `OUT`
  ([Interactive report](#interactive-report)).
- **`pareto OUT --verdicts FILE`** compares answer strength, call time and full time on the ported corpora
  ([Strength and cost](README.md#strength-and-cost)).
- **`port NAME CHECKOUT OUT`** translates tests or rewrite rules in `CHECKOUT` into `OUT/NAME.tsv` and
  `OUT/NAME.upstream`. It reports coverage and compares both files and the upstream licences with the copies in
  `corpora/`. A missing or different file gives exit status 1. `--update` replaces the copies instead.
  `--list-skipped` prints each skipped case ([Ported corpora](CORPORA.md#ported-corpora)).

## Report

`run` and `table` print a Markdown report with one row per answerer and one column per corpus. The first answerer sets
the baseline for the time and canonical-form tables. An answerer without answers to a corpus shows `-` in that
corpus's column, and the other tables of that corpus leave it out.

- **shortfall, per aspect:** proofs decided, ranges, signs and literal folds. The shortfall of a corpus is the set of
  queries on which some answerer falls short of the best answer any answerer gave: a decided proof, a literal fold, or
  the intersection of all ranges. Each cell counts the queries of that set that the answerer falls short on, in bold
  for the fewest, and in parentheses how many only it answers best. An unanswered query falls short of a decided
  proof, a literal fold or a finite range end, and ties with `Indeterminate`, a non-literal form or an unbounded range.
  When two ranges are each tighter at a different end, both fall short, because their intersection is tighter than
  either. Conflicting answers all fall short, because none of them is known to be the best one.
- **measured query time:** each answerer's sum of per-query times against the baseline's, over the queries both
  answered. Shared setup counts once even if the query whose time includes it falls outside the comparison. Each
  time is the fastest of the `--repeat` passes. Three factors make these times lower bounds on the cost of
  answering queries with Halide, PyTorch and TVM.

  - These answerers time one library call per query and exclude extra calls that refine the answer.
    musym and its core time every call.
  - They do not time entering the facts. musym and its core do, once per distinct fact list.
  - PyTorch keeps SymPy's caches from one pass to the next.

  Z3's time covers every call of a query, up to two for a proof and four for a range, and asserting the facts in each
  call. Translating the query and the facts into Z3 terms is not timed. `upstream` has no time and shows `-`.

  One difference favours musym and its core: they normalize an expression when they build it, which here happens
  while parsing and is not timed. Halide and Z3 do that work in their timed call.

  All times exclude printing. Between queries, musym keeps its reasoning caches. Per fact list, the core reuses a
  reasoner, PyTorch a `ShapeEnv`, Halide its encoded facts and TVM an `Analyzer`, except in `tvm-z3`'s calls to Z3. Z3
  keeps no state.

  The table counts each distinct query once in file order, regardless of `calls`. Repeated queries and cache hits
  weigh more in the recorded workload. If either answerer leaves a query unanswered, both sums omit it but still count
  setup shared with a counted query. Later queries can still use entries musym cached during the excluded query.
  Only a Release build of `musym-bench` gives times comparable with the other libraries, which are optimised
  builds.
- **full query time:** sums [full times](ADAPTERS.md#answerers-and-timing) over the same queries as the measured time table. Only
  Z3 uses its measured time in both tables. If either required full timing file is missing, the table shows `-` and
  the JSON omits `nanoseconds_full` for that pair. The report omits the table if no pair qualifies. Halide, PyTorch
  and TVM include all calls used to compute the answer and encode the facts. Queries with the same fact list share
  Halide's encoded facts, PyTorch's `ShapeEnv` and TVM's `Analyzer`. PyTorch and TVM also share them across compiles.
  `tvm-z3` also encodes the facts for each proof that asks Z3. For musym and its core, full time includes parsing the
  input text. Neither table includes translating queries into the other libraries' expressions.
- **canonical form equal:** the share of `canon` queries both answered whose normalised forms equal the baseline's, and
  how many of the differing forms have an exact division in the baseline's form only.
- **unanswered:** per answerer, the queries it gives no answer to. In parentheses, two kinds of answer that the report
  cannot use: the answers `--invalid` names, and the canonical forms that `normalize` cannot represent in the core's
  syntax.
- **conflicts:** pairs of answers that cannot both hold: `True` against `False`, disjoint ranges or signs, different
  literals.
- **pairwise:** per corpus and aspect, how many queries the row answerer answers more strongly than the column one,
  over the queries both answered. A stronger answer is a proof that one side decides and the other leaves
  `Indeterminate`, a range inside the other, or a literal fold. Ranges tighter at one end and looser at the other are
  listed after the table. The baseline's row and column hold the counts of `compare`.

`--invalid FILE` names answers known to be invalid, one `corpus<TAB>answerer<TAB>line` per line. The report counts them
as unanswered, so that they are never the best answer.

`python/tests/table_test.py` uses sample answers to check conflicts, which answers fall short, shortfall counts,
the direction of pairwise comparisons, shared setup times, the lines selected by `--invalid` and the reasons
queries went unanswered. With Python 3.12 or newer, CTest runs `python -m musym_bench.setup_check` to verify
which queries share setup work, which query includes its time and whether `normalize` preserves those entries.

## Interactive report

Generate a self-contained HTML report from an existing run, without rerunning the answerers:

```sh
python -m musym_bench report /tmp/bench -o /tmp/bench-report.html
```

Open the file in a browser with `DecompressionStream` support. The report embeds compressed data for each corpus;
it needs no server, network connection or JavaScript packages.

Keep the run's `.answers`, `.full.answers`, `.normalized` and `.tsv` files. The query list and latency chart need
details that `summary.json` and the expected answers omit. If the run lacks a `.tsv` file, the generator reads the
corpus from `corpora/`. It skips engines with no answers for that corpus and rejects incomplete answer files.

Choose a corpus, baseline and query kind to compare each engine's gains and losses. Count each distinct query once
or weight it by its recorded call count. The report lists mixed bounds, conflicting answers and missing answers
separately. Click a count to inspect the queries, original and normalised answers, facts and timings. You can search
and sort the list or export it to CSV with both sets of times and their shared setups. Canonical-form agreement
compares normalised text. It measures neither literal folding nor correctness.

**Query speed** shows [call and full times](ADAPTERS.md#answerers-and-timing) side by side. For each engine and the baseline,
the generator totals times over queries of the selected kind that both answered. Each selected query and each setup it uses
counts once, even if the query that originally included the setup cost falls outside that pair's selection.
The browser displays these totals and calculates speed ratios only when both totals are positive.

**Timing** selects the times for the latency chart and query list. The default is **Full**. For engines that record
both times, the answers in `.full.answers` must match the raw `.answers` from the same run. If `.full.answers` is
missing, the report shows `—` for full times. It never substitutes call times. Z3 uses one measurement
for both modes. `upstream` has no timings.

The latency chart includes only engines with the selected timing. It counts each query once if all those engines
gave usable answers. Zero times count toward totals and percentiles and appear at the left edge of the chart.
The logarithmic chart needs at least one positive time. Across repeats, C++ answerers keep the fastest time for
each query and each shared setup independently.

The chart shows how latency varies across queries. It does not estimate uncertainty across runs. Setup costs and
worker concurrency vary by engine as described in [Answerers and timing](ADAPTERS.md#answerers-and-timing). Neither the totals nor counts weighted by call frequency
measure the original compiler workload's runtime or cache behaviour.

To attach individual referee verdicts, export them when checking a comparison:

```sh
python -m musym_bench referee /tmp/bench/mlir.tsv \
    /tmp/bench/mlir.musym-high.normalized /tmp/bench/mlir.musym-medium.normalized \
    --jsonl /tmp/bench/referee-mlir.jsonl
python -m musym_bench report /tmp/bench -o /tmp/bench-report.html \
    --verdicts /tmp/bench/referee-mlir.jsonl
```

`--verdicts` can be repeated. Each JSONL record identifies the corpus and its SHA-256 digest, answerer, 1-based line,
query kind, original answer text, verdict, resource limit and comparison label. The generator checks that verdicts
match the loaded corpus and answers. It skips a verdict whose corpus or answerer is not in the report and prints how
many it skipped. It rejects a file whose verdicts it would all skip. Claims without an exported verdict are
unchecked; aggregate referee logs cannot establish their status.
Invalid claims are excluded from strength and timing comparisons while their original answers remain inspectable.
`--invalid FILE` accepts the same known-invalid list as `run` and `table`.

Use `--corpora` and `--answerers` to limit the report, or `--title` to label a run in the page's heading. Generate
separate reports for separate measurements; copying results from different runs into one directory does not make their
timings comparable.

## Pareto comparison

Run `python -m musym_bench pareto OUT --verdicts FILE` to compare answerers on the seven [ported corpora](CORPORA.md#ported-corpora). Use `--corpora`
to select a subset. The command prints one table for the selected corpora combined, then the query counts and Pareto
frontier of each corpus. `--json FILE` also saves the results by corpus.

Each selected corpus needs answers from `musym-low`, `musym-medium`, `musym-high`, `halide`, `torch`, `tvm`, `tvm-z3`
and `z3`. All except Z3 need separate full times. It also needs `upstream`, which can establish the best answer but
receives no score.

Run [`referee`](#referee) with each answerer in the `OTHER` position, including `upstream`. Use
`--every 1 --jsonl FILE` to check every claim. Repeat `--verdicts FILE` for each output file.

After running all nine answerers with `run TOOL /tmp/bench --answerers ...`, check the claims
and save the comparison in Bash.

```sh
OUT=/tmp/bench
for corpus in xla-tests tinygrad-tests tvm-tests halide-tests halide-rules halide-rule-instances jax-tests; do
    for answerer in musym-low musym-medium musym-high halide torch tvm tvm-z3 z3 upstream; do
        baseline=musym-high
        [ $answerer = musym-high ] && baseline=z3
        python -m musym_bench referee $OUT/$corpus.tsv $OUT/$corpus.{$baseline,$answerer}.normalized --every 1 \
            --jsonl $OUT/$corpus.$answerer.verdicts.jsonl
    done
done
python -m musym_bench pareto $OUT $(printf -- '--verdicts %s ' $OUT/*.verdicts.jsonl) --json $OUT/pareto.json
```

The command ignores verdicts outside the selected corpora. It fails if a claim that could earn credit
lacks a verdict, a corpus has no informative query or a time ratio cannot be computed or is non-positive.
See [Strength and cost](README.md#strength-and-cost) for the scoring rules. Unlike the pairwise report,
this comparison includes the time spent on failed attempts.

## Referee

`referee CORPUS BASELINE OTHER` uses Z3 to check stronger claims, conflicts and different canonical forms. It selects
proofs the baseline leaves undecided, tighter ranges or signs, literal folds, different canonical forms, and answers
to queries the baseline leaves unanswered. When the answers conflict or each range is
tighter at a different end, it checks both sides. Swapping `BASELINE` and `OTHER` checks the baseline's stronger claims;
`--every K` also checks every K-th other claim.

The referee uses normalised answers to select claims, then checks the original printed answers. For a `.normalized`
file it reads the adjacent `.answers` file if available. Otherwise it uses the supplied answer file.

Z3 reads both syntaxes over integer symbols with exact rationals. A quotient stays an integer numerator over an integer
denominator, and rounding it uses Z3's integer division. Only a comparison of quotients with a symbolic denominator
uses real terms. If Z3 leaves a claim undecided, the referee retries it with every term real and rounding as `ToInt` of
the real quotient, applying `--rlimit` to each encoding. Some claims are settled in only one encoding.

The encodings settle different cases in the referee tests. Integer terms let Z3 prove that `x > y` implies
`x - y >= 1`, while real terms let it refute an incorrect merge of nested floor divisions with a negative divisor
(`python/tests/referee_test.py`).

Each checked claim receives one of these verdicts:

- **valid:** Z3 proves the claim wherever the facts hold and the query is defined. Divisors must be nonzero, every
  `exactdiv` must be exact, and a `canon`, `range` or `sign` query must have an integer value. The answer must be defined
  there too. A range therefore covers the integers the value takes: `1,1` for `(1/2)*x` under `1 <= x` and `x <= 3`.
- **invalid:** Z3 finds such a point where the claim fails, and evaluating the claim there confirms it.
- **unknown:** Z3 neither proves nor refutes the claim within `--rlimit`, a deterministic resource limit corresponding
  to about 2 s per claim.
- **timed out:** Z3 still runs after 60 s, past `--rlimit`, and the claim's process is killed. Z3 does not count all of
  its work against the resource limit, so unlike the other verdicts, this one depends on the machine.
- **unsupported:** the referee cannot parse the text.

`referee` exits with status 1 when it finds an invalid claim, and with 0 for any combination of the other verdicts.

The tests in `python/tests/referee_test.py` check claim selection, verdicts on hand-written answers, and exit status.
They cover mixed ranges, invalid canonical forms, divisions and remainders by negative divisors, answers to queries the
baseline leaves unanswered, and which integer values a quotient can take.

`--jsonl FILE` writes one JSON object per checked claim, including inconclusive verdicts. Each record contains the
corpus name, `corpus_sha256` (SHA-256 of the corpus file bytes), answerer, one-based corpus line, kind, printed answer,
verdict, `rlimit` and comparison label. Unselected queries do not have records; absence does not establish validity.

## Expected answers

CTest checks determinism for each available corpus at each effort. If `expected/<corpus>.<answerer>.xz`
exists, CTest also compares each answer with the corresponding line and fails on any difference. It skips missing
corpora and checks only determinism where there are no expected answers.

Use `bless` to record a baseline or update it after a change to musym or its core.

```sh
cmake --build build/bench
python -m musym_bench bless build/bench/musym-bench
cmake --build build/bench    # unpack the new answers and register the comparisons
```

Before replacing an existing file, `bless` reports changes by category, including stronger and weaker answers.
For example, `mlir, musym-medium: range: tighter 2` would mean two ranges became tighter on `mlir`.
If line counts differ, `bless` reports them and skips the comparison. Use `referee` to check new claims.

## Recording

Recording requires the CMake option `MUSYM_QUERY_RECORDER` and a `MUSYM_RECORD` path prefix in an existing directory.
Without the build option, the recorder compiles away and the environment variable has no effect:

```sh
cmake -B <the build that links musym> -DMUSYM_QUERY_RECORDER=ON   # then build your program
MUSYM_RECORD=/tmp/rec/app <your program>              # writes /tmp/rec/app.<pid>.tsv and .calls
python -m musym_bench merge /tmp/rec/app new.tsv
```

Each process writes its own query and count files. [QueryRecorder.hpp](../lib/QueryRecorder.hpp) documents their
names, when they are written, what is recorded, failure handling and the overhead of the build option. The query file
has the [corpus](#corpus) line format.

`merge` counts each query once when a process exits abnormally without a `.calls` file. It also drops an incomplete
last line from the query file.

Recordings omit the reasoning effort. A query asked at two efforts occupies one line. The answerer you
choose at replay time determines the effort.

The recording test checks query preservation and call counts across threads. It records `check` with 4 threads on one
query of each kind followed by the first queries of `mlir`, then records `check` on that recording. The first recording
must contain every kind, and its calls must total how often `check` asked the input queries. Both recordings must
contain the same queries, and each count in the second must match how often `check` asked the query.

CMake registers `python -m musym_bench.recording_check` with CTest when `MUSYM_QUERY_RECORDER` is enabled and
`xz`, Python 3 and `corpora/mlir.tsv.xz` are available. Run it under ThreadSanitizer to catch data races.
The test uses only the Python standard library, so CTest adds the package's source directory to `PYTHONPATH`.

### Recorded compiles

A recording can span multiple compilations. Queries appear in order of first use
within each compilation. `corpora/<corpus>.compiles` lists the first line of each compilation.
`musym-bench answer --compiles` and `run` reset musym's reasoning state at each boundary because independent
compilations start with empty caches. Interned expressions remain.

## Corpus

A corpus stores one query per line with four tab-separated columns:

1. kind: `canon`, `prove`, `range` or `sign`;
2. calls: how often the recorded run asked the query, 1 in a generated corpus;
3. text: an expression, or a relation for `prove`, in SymEngine syntax (`floor((1/2)*x)`) or the core printer's
   syntax (`floordiv(x, 2)`). Older corpora use SymEngine syntax. musym now prints core syntax.
4. facts: predicates separated by `\x1f`, or an empty field when there are no facts. Older recordings and generated
   corpora can also include `Contains(x, Integers)` declarations. musym ignores those declarations because all
   symbols are integers.

A query's ID is its one-based line number, so the content and order of each benchmark corpus must stay fixed.

## Answers

`answer` writes a `#` header naming the command, followed by one line per query with its line number, kind,
nanoseconds and answer. For queries that use shared setup, a fifth column lists comma-separated
`kind@line:nanoseconds` entries. `line` identifies the query whose time includes the setup. For example,
`prepare@3:1200` on line 7 means that query 7 uses facts that query 3 prepared in 1200 ns. The kinds are `parse`,
`encode` for Halide, and `prepare`. Sum the third column for the whole file. For a subset of queries, use `total_time`
in `musym_bench/answers.py` to include shared setup exactly once.

Answer text depends on the query kind:

- `prove`: `True`, `False` or `Indeterminate`.
- `sign`: `Negative`, `NonPositive`, `Zero`, `NonNegative`, `Positive` or `Indeterminate`.
- `range`: `lo,hi`. Each end is an integer, or `-inf` or `inf` when a finite bound cannot be proved.
- `canon`: the canonical form, in musym's printed syntax or in the core's.

Failures do not count as answers, including a `range` with failure markers at both ends. The tool writes `!unparsed`
when the query or a fact does not parse, `!error` when musym throws, and `!unsupported` when Halide, Z3, PyTorch or
TVM cannot express the query. Z3 also writes `!unsupported` for a `canon` query whose range has more than one value.
Z3 and `tvm-z3` write `!timeout` after 60 s by default. For `tvm-z3`, `--z3-deadline` sets this limit.
`normalize` writes `!unrepresentable` for a canonical form the core cannot represent.
