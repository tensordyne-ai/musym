# Can musym decide SMT-COMP problems?

A compiler usually asks whether a comparison follows from a set of facts. SMT-COMP asks whether the facts
can hold at all. We try both ways of posing the problem and compare the answers with the competition results.
This experiment is independent of the [compiler queries](../README.md).

`musym-bench smt` reads one SMT-LIB script in an integer logic. `python -m musym_bench.smtcomp` runs the
single-query benchmarks and reports what musym decides, what it cannot translate and how long it takes.

## Running

From the directory containing `bench/`, [build the tool and install the Python package](../TOOLS.md#running).
The commands below also need `curl`, `zstd` and `tar`. You can skip the compiler corpora.

The official results determine which benchmarks to run for the selected year (2026 by default). Zenodo hosts the
SMT-LIB files. Each logic's archive is about 0.2 to 0.7 GB. The selected files for `QF_IDL`, `QF_LIA` and `QF_NIA`
take about 3 GB after extraction.

```sh
OFFICIAL=~/data/smtcomp/official BENCHMARKS=~/data/smtcomp/benchmarks
mkdir -p $OFFICIAL $BENCHMARKS
for f in benchmarks-2026.json.gz results-sq-2026.json.gz; do
  curl -fL -o $OFFICIAL/$f https://raw.githubusercontent.com/SMT-COMP/smt-comp.github.io/master/data/$f
done
for logic in QF_IDL QF_LIA QF_NIA; do   # SMT-LIB release 2025 (non-incremental), which SMT-COMP 2026 used
  python -m musym_bench.smtcomp select $OFFICIAL --logics $logic > $OFFICIAL/selected-$logic.txt
  curl -fL https://zenodo.org/api/records/16740866/files/$logic.tar.zst/content | zstd -dc \
    | tar -x -C $BENCHMARKS -T $OFFICIAL/selected-$logic.txt
done
python -m musym_bench.smtcomp run $OFFICIAL /tmp/smtcomp --tool build/bench/musym-bench --benchmarks $BENCHMARKS \
  --answerers musym-low musym-medium musym-high musym-medium-sat musym-high-sat z3 --timeout 60 --jobs 8 --memory-gb 2
python -m musym_bench.smtcomp report $OFFICIAL /tmp/smtcomp --timeout 60      # prints the Markdown report
python -m musym_bench.smtcomp fidelity $OFFICIAL --tool build/bench/musym-bench --benchmarks $BENCHMARKS
```

`run` starts a separate process for each benchmark. It limits each process to `--memory-gb` GiB of address space and
kills the process group after `--timeout` seconds of wall time. It appends one JSON record per benchmark to
`OUT/<answerer>.jsonl` and skips benchmarks with complete records on the next run. Use a Release build to compare times.
`run` and `fidelity` require Linux because macOS cannot enforce the address-space limit. The `z3` answerer runs Z3 on the
original script. The Python package pins `z3-solver`. Use `--z3` to specify the executable.

## Translation

`musym-bench smt ANSWERER SCRIPT` translates the script to musym predicates. It prints one JSON object with the answer,
translation statistics, and translation and reasoning times. `--print-facts` prints the predicates and skips reasoning.
`--satisfiable` selects the satisfiability check (see [Reasoning modes](#reasoning-modes)).

A supported script is satisfiable exactly when all translated predicates can hold under the same assignment.

- Each `Int` constant becomes a musym symbol. For each `Bool` constant `b`, the translator adds the integer bounds
  `0 <= b` and `b <= 1` and uses `b >= 1` for the Boolean value.
- The translator expands `let` and `define-fun` and discards `!` annotations. musym shares identical expressions.
- The translator puts Boolean formulas in negation normal form over comparisons with zero. It uses each top-level
  comparison directly as a predicate. For other top-level conjuncts `F`, it builds `g <= 0` to hold exactly when `F` holds.
  The encoding uses `max` for conjunction, `min` for disjunction, `abs(v)` for `v == 0`, and `1 - abs(v)` for `v != 0`.
  Over the integers, the negation of `v <= 0` is `1 - v <= 0`.
- An integer `ite(c, t, e)` becomes `max(t, e)` or `min(t, e)` if `t` and `e` are unconditional and `c` orders them.
  Otherwise a comparison over the term becomes a disjunction of cases, with each case requiring its condition.
  The translator supports up to 64 cases per term.
- SMT-LIB uses Euclidean `div` and `mod`, with unspecified values for division by zero. musym leaves division by zero
  undefined. The divisor must reduce to a nonzero integer literal `k`. For `div`, the translator uses floor division
  by `|k|` and negates the quotient if `k` is negative. For `mod`, it uses the floor remainder by `|k|`.

Each `unsupported` result gives a reason. Examples include a sort other than `Int` or `Bool`, an uninterpreted function,
a quantifier, a nonliteral or zero divisor, a literal outside the signed 64-bit range, an overflow when building a
musym expression, a symbol declared or defined twice, and zero or multiple `check-sat` commands. The translator also
rejects terms and definitions that exceed the stack-based depth limit. A Release build allows one translation level per
4 KiB of the soft stack limit. `run` sets the soft limit to 256 MiB or the hard limit, whichever is lower.

## Reasoning modes

Both modes use musym's public API.

**Entailment** (`musym-low`, `musym-medium`, `musym-high`). A script with conjuncts `A1 … An` is unsatisfiable exactly
when some `Ai` is false on every assignment that satisfies the others. For each `Ai`, `smt` calls `prove(Ai, facts)` with
all the other conjuncts and the Boolean domain facts. It starts with the last conjunct and stops at the first `False`.
`False` means that the facts imply the negation of `Ai`. If `prove` detects contradictory facts, it leaves the query
undecided. Each query has its own fact set. In the worst case, musym prepares and interns `n` sets with `n - 1`
conjuncts each, which makes the time and memory for these sets grow quadratically with `n`.

**Satisfiability** (`musym-medium-sat`, `musym-high-sat`, or `smt --satisfiable`). `smt` calls `isSatisfiable` with all
conjuncts and Boolean domain facts at Medium. The High mode repeats the check at High if Medium leaves it undecided.
At Medium, `False` means fact preparation found a contradiction (`core`). A result from the High check means the
Integer Set Library (ISL) ruled out a solution (`isl`, `False`) or musym found a satisfying assignment by sampling
(`point`, `True`). The satisfiability check can leave `x*x < 0` undecided even when `prove` can disprove it.

- `unsat` means a conjunct simplified to `false` during translation or the reasoning call returned `False`.
- `sat` means all conjuncts simplified to `true` during translation or `isSatisfiable` returned `True`.
- `unknown` means musym did not decide the result. The harness reports this answer directly.

## Local and competition runs

- The example above runs eight benchmarks in parallel per answerer on one machine. It limits each benchmark to 60 s
  of wall time and 2 GiB of address space. The competition uses a dedicated node per benchmark with limits of 1200 s
  and 30 GB. A `memout` or `timeout` reflects the limits of the local run.
- The local run uses the original scripts without BenchExec or scrambling. Changing symbol names and assertion order
  cannot tune musym's heuristics, but assertion order determines the order of entailment queries.
- The official results come from the competition's machines and use its limits. The report uses their recorded wall
  times to count answers within the local time limit. Local Z3 runs under the same limits as musym and provides a time
  reference for this machine.
- The expected answer comes from the benchmark's status. For `unknown` status, the report uses a `sat` or `unsat` answer
  if all official solvers that gave either answer agree. A solved answer without an expected answer is `unchecked` and
  still contributes to the solved counts.
- Most musym answers are `unsat`. Only the satisfiability mode can return `sat` for scripts that do not simplify to
  `true` during translation. The report gives counts of correct, wrong and missed answers per logic and family.

## Report

`report` prints these results by logic.

- Solved counts within the local time limit for the official solvers and local answerers on the subset with the shape
  of query musym is designed for. Each benchmark in this subset translates to at most 256 comparisons in a conjunction
  with no other Boolean structure or Boolean constants.
- Counts of expected answers and each answerer's outcomes, including correct, wrong, unchecked, unknown, unsupported,
  timeout, memout, error and missing results. A crash is an error, and so is an `unknown` after a musym query threw.
- The competition's solved, `sat` and `unsat` counts within 1200 s and in its "24 seconds" category. The table adds the
  local answerers and shows counts within the local time limit for every row.
- Each musym answerer's results by family, the share of translated assertions that consist of one comparison, and the
  reasons benchmarks are unsupported.
- Results for each of the Medium and High entailment and satisfiability modes. The combined counts for each effort count
  a benchmark as correct if either mode answers correctly and as wrong if either answers incorrectly.
- Outcomes for expected-`unsat` benchmarks grouped by translated structure, and median times on the benchmarks each
  musym answerer decides correctly, next to Z3's and the fastest correct official solver's.

`fidelity` checks the translation independently of musym's reasoning. It samples up to `--per-family` benchmarks with
a known status per logic and family (three by default). The referee gives Z3 the translated musym predicates and the
conditions that ensure every term is defined. It prints benchmarks where Z3 decides the opposite of the stated status. It
counts incomplete translations (`unsupported`, `memout`, `error` or `timeout`) without checking them.
