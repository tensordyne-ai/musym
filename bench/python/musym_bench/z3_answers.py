# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Answers a corpus with z3, as a reference for what an SMT solver decides within a resource limit.

usage: python -m musym_bench.z3_answers CORPUS ANSWERS [--rlimit N] [--deadline S] [--jobs N] [--repeat N]

Writes an answer file (bench/TOOLS.md) with z3's answers, encoded as the referee encodes queries:
- prove: True or False when z3 proves the relation or its negation within `--rlimit`, else Indeterminate;
- range: the bounds of z3's optimizer that z3 then proves, -inf or inf where there is none. z3's optimizer can return a
  bound that does not hold on a nonlinear objective, so each one must also be proved;
- sign: the sign of that range;
- canon: the literal when the range has one value, else `!unsupported`: z3 has no canonical forms.

A query that z3 raises an error on is `!unsupported`. A query on which z3 still runs after `--deadline` seconds, past
its resource limit, is killed and `!timeout`, with the deadline as its time.

Each query gets a z3 context of its own and a deterministic resource limit, so the answers do not depend on the
queries answered before or on machine load. Each query's time is z3's, the fastest of `--repeat` passes; `--jobs` worker
processes answer the queries in parallel, by default one per two CPUs: one per CPU doubles each query's time.
"""

# ruff: noqa: T201  # a command-line tool that prints a summary

import argparse
import json
import multiprocessing
import pathlib
import time

import z3

from musym_bench.answers import Answer, sign_of, write_answers
from musym_bench.corpus import read_corpus
from musym_bench.referee import DEADLINE, Encoder, UnsupportedError, arith, formula, literal, within


def decides(hypotheses: list[z3.BoolRef], claim: z3.BoolRef, rlimit: int) -> bool:
    """Whether z3 proves `claim` under `hypotheses` within the resource limit `rlimit`."""
    solver = z3.Solver(ctx=claim.ctx)
    solver.set("rlimit", rlimit)
    solver.add(*hypotheses, z3.Not(claim))
    return solver.check() == z3.unsat


def bound(hypotheses: list[z3.BoolRef], value: z3.ArithRef, rlimit: int, *, lower: bool) -> int | None:
    """The lower or upper bound of `value` that z3's optimizer finds and z3 proves, or None."""
    optimizer = z3.Optimize(ctx=value.ctx)
    optimizer.set("rlimit", rlimit)
    optimizer.add(*hypotheses)
    objective = optimizer.minimize(value) if lower else optimizer.maximize(value)
    if optimizer.check() != z3.sat:
        return None
    found = literal(objective.value())
    if found is None:
        return None
    holds = decides(hypotheses, value >= found if lower else value <= found, rlimit)
    return found if holds else None


def answer(job: tuple[str, str, list[str], int]) -> tuple[str, int]:
    """The answer to one query and z3's nanoseconds for it."""
    kind, text, facts, rlimit = job
    encoder = Encoder()
    try:
        hypotheses = [encoder.relation(f) for f in facts if not f.startswith("Contains(")]
        if kind == "prove":
            question = encoder.relation(text)
        else:
            # As the referee: a range holds the integers the value takes.
            question, is_integer = encoder.expression(text)
            hypotheses.append(is_integer)
    except UnsupportedError:
        return "!unsupported", 0
    hypotheses += encoder.defined
    start = time.perf_counter_ns()
    try:
        if kind == "prove":
            result = "True" if decides(hypotheses, formula(question), rlimit) else None
            if result is None:
                result = "False" if decides(hypotheses, formula(z3.Not(question)), rlimit) else "Indeterminate"
            return result, time.perf_counter_ns() - start
        low = bound(hypotheses, arith(question), rlimit, lower=True)
        high = bound(hypotheses, arith(question), rlimit, lower=False)
    except z3.Z3Exception:
        # An error of one query leaves it unanswered instead of aborting the corpus.
        return "!unsupported", time.perf_counter_ns() - start
    elapsed = time.perf_counter_ns() - start
    if kind == "range":
        return f"{'-inf' if low is None else low},{'inf' if high is None else high}", elapsed
    if kind == "sign":
        return sign_of(low, high), elapsed
    return (str(low) if low is not None and low == high else "!unsupported"), elapsed


def answer_within(job: tuple[str, str, list[str], int], deadline: float) -> tuple[str, int]:
    """The answer of `answer` from a forked child process, or `!timeout` and `deadline` if z3 still runs then."""
    result = within(deadline, lambda: json.dumps(answer(job)))
    if result is None:
        return "!timeout", int(deadline * 1e9)
    text, nanoseconds = json.loads(result)
    return text, nanoseconds


def answer_repeatedly(job: tuple[str, str, list[str], int, float, int]) -> tuple[str, int]:
    """The answer to one query and z3's nanoseconds for it, the fastest of the job's passes.

    A query that times out is not asked again.
    """
    kind, query, facts, rlimit, deadline, repeat = job
    text, nanoseconds = answer_within((kind, query, facts, rlimit), deadline)
    for _ in range(repeat - 1 if text != "!timeout" else 0):
        again, elapsed = answer_within((kind, query, facts, rlimit), deadline)
        if again != text:
            raise RuntimeError(f"z3 answers {kind} {query} with {text}, then with {again}")
        nanoseconds = min(nanoseconds, elapsed)
    return text, nanoseconds


def main() -> None:
    """Answers the corpus given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("answers", type=pathlib.Path)
    parser.add_argument("--rlimit", type=int, default=10_000_000, help="z3 resource limit per call, about 2 s")
    parser.add_argument("--deadline", type=float, default=DEADLINE, help="seconds after which a query is killed")
    parser.add_argument("--jobs", type=int, default=max(1, multiprocessing.cpu_count() // 2))
    parser.add_argument("--repeat", type=int, default=1, help="passes; each query keeps its fastest time")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    queries = read_corpus(args.corpus)
    jobs = [(kind, text, facts, args.rlimit, args.deadline, args.repeat) for kind, text, facts in queries]
    with multiprocessing.Pool(args.jobs) as pool:
        answers = pool.map(answer_repeatedly, jobs, chunksize=16)
    header = f"musym_bench.z3_answers --rlimit {args.rlimit} --repeat {args.repeat}"
    rows = [Answer(kind, ns, text) for (kind, _text, _facts), (text, ns) in zip(queries, answers, strict=True)]
    write_answers(args.answers, header, rows)
    unsupported, timed_out = (sum(text == reason for text, _ns in answers) for reason in ("!unsupported", "!timeout"))
    seconds = sum(ns for _text, ns in answers) * 1e-9
    print(f"queries {len(answers)}, unsupported {unsupported}, timed out {timed_out}, z3 {seconds:.3f} s")


if __name__ == "__main__":
    main()
