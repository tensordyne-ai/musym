# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Generates a hypothetical MLIR/TVM workload of affine loop-nest queries.

Queries cover bounded induction variables, constant tile sizes, floor division and mod by constants, nested min/max
for partial tiles, and a few symbolic products. Write the corpus with `python -m musym_bench generate mlir OUT`.
"""

import random

from musym_bench.corpus import Query, integers

TILES = [8, 16, 32, 64, 128, 256]
SIZES = ["N", "M", "K", "seq", "batch", "hidden"]


def loop_facts(iv: str, n: str, t: int, partial: bool, divisible: bool) -> list[str]:
    """The facts that bound induction variable `iv` of a loop over `n` in tiles of `t`."""
    f = [f"0 <= {iv}"]
    f.append(f"{iv} <= -1 + ceiling((1/{t})*{n})" if partial else f"{iv} <= -1 + floor((1/{t})*{n})")
    f += [f"1 <= {n}", f"{n} <= 1048576"]
    if divisible:
        f.append(f"0 == mod({n}, {t})")
    return f


def inner_facts(j: str, iv: str, n: str, t: int, partial: bool) -> list[str]:
    """The facts that bound index `j` inside tile `iv` of size `t` of a loop over `n`."""
    f = [f"0 <= {j}"]
    f.append(f"{j} <= -1 + min({t}, {n} - {t}*{iv})" if partial else f"{j} <= {t - 1}")
    return f


def gen(seed: int) -> list[Query]:  # noqa: C901, PLR0912  # one flat generator keeps the query order
    """The affine loop-nest queries, generated and shuffled from `seed`."""
    rng = random.Random(seed)  # noqa: S311  # seeded, reproducible corpus
    out: list[Query] = []

    def q(k: str, e: str, f: list[str]) -> None:
        out.append((k, e, sorted(set(f))))

    for n in SIZES:
        for t in TILES:
            for partial in (False, True):
                for divisible in (False, True):
                    if divisible and partial:
                        continue
                    iv, j = "i", "j"
                    lf = loop_facts(iv, n, t, partial, divisible) + integers(iv, n)
                    jf = inner_facts(j, iv, n, t, partial) + integers(j)
                    facts = lf + jf
                    idx = f"{t}*{iv} + {j}"
                    # canonicalize: index expressions and tile remainders
                    for e in [
                        idx,
                        f"floor((1/{t})*({idx}))",
                        f"mod({idx}, {t})",
                        f"min({t}, {n} - {t}*{iv})",
                        f"max(0, min({n}, {t} + {t}*{iv}) - {t}*{iv})",
                        f"{n} - {t}*floor((1/{t})*{n})",
                        f"mod({n}, {t})",
                        f"{t}*ceiling((1/{t})*{n})",
                        f"ceiling((1/{t})*{n}) - floor((1/{t})*{n})",
                        f"{t}*{iv} + {t}",
                        f"min({n}, {t} + {t}*{iv}) - {t}*{iv}",
                        f"floor((1/{t})*({idx} + {t - 1}))",
                        f"mod({idx} + {t}, {t})",
                        f"{n} - {idx}",
                        f"floor((1/2)*mod({idx}, {t}))",
                    ]:
                        q("canon", e, facts)
                    # prove: bounds checks, tile identities, divisibility
                    for e in [
                        f"{idx} <= -1 + {n}",
                        f"{idx} < {n}",
                        f"{t}*{iv} <= {n}",
                        f"{t} + {t}*{iv} <= {n}",
                        f"floor((1/{t})*({idx})) == {iv}",
                        f"mod({idx}, {t}) == {j}",
                        f"0 <= mod({n}, {t})",
                        f"mod({n}, {t}) < {t}",
                        f"{n} <= {t}*ceiling((1/{t})*{n})",
                        f"0 == mod({n}, {t})",
                        f"{t}*{iv} < {n}",
                        f"0 < min({t}, {n} - {t}*{iv})",
                        f"min({t}, {n} - {t}*{iv}) <= {t}",
                        f"{idx} != {n}",
                        f"{t}*floor((1/{t})*{n}) <= {n}",
                        f"{j} < {t}",
                    ]:
                        q("prove", e, facts)
                    for e in [
                        idx,
                        f"min({t}, {n} - {t}*{iv})",
                        f"mod({n}, {t})",
                        f"{n} - {t}*{iv}",
                        f"floor((1/{t})*{n})",
                    ]:
                        q("range", e, facts)
                    # two-level tiling: i over tiles of t, j over sub-tiles of t2, k inside
                    t2 = rng.choice([x for x in TILES if x < t] or [t])
                    k = "k"
                    facts2 = [
                        *lf,
                        f"0 <= {j}",
                        f"{j} <= {t // t2 - 1}",
                        f"0 <= {k}",
                        f"{k} <= {t2 - 1}",
                        *integers(j, k),
                    ]
                    idx2 = f"{t}*{iv} + {t2}*{j} + {k}"
                    for e in [
                        idx2,
                        f"floor((1/{t})*({idx2}))",
                        f"mod({idx2}, {t})",
                        f"floor((1/{t2})*mod({idx2}, {t}))",
                        f"mod({idx2}, {t2})",
                    ]:
                        q("canon", e, facts2)
                    for e in [
                        f"{idx2} < {n}",
                        f"floor((1/{t})*({idx2})) == {iv}",
                        f"mod({idx2}, {t2}) == {k}",
                        f"floor((1/{t2})*mod({idx2}, {t})) == {j}",
                        f"{idx2} <= -1 + {n}",
                    ]:
                        q("prove", e, facts2)
                    q("range", idx2, facts2)
    # symbolic strides and a few products (matmul-style indexing)
    for a, b in [("M", "N"), ("batch", "seq"), ("seq", "hidden")]:
        for t in TILES[:3]:
            facts = [
                f"1 <= {a}",
                f"1 <= {b}",
                f"{a} <= 65536",
                f"{b} <= 65536",
                "0 <= r",
                f"r <= -1 + {a}",
                "0 <= c",
                f"c <= -1 + {b}",
            ]
            facts += integers(a, b, "r", "c")
            for e in [
                f"{b}*r + c",
                f"floor((1/{b})*({b}*r + c))",
                f"mod({b}*r + c, {b})",
                f"{a}*{b}",
                f"{t}*ceiling((1/{t})*{b})*r + c",
            ]:
                q("canon", e, facts)
            for e in [
                f"{b}*r + c < {a}*{b}",
                f"{b}*r + c <= -1 + {a}*{b}",
                f"floor((1/{b})*({b}*r + c)) == r",
                f"0 < {a}*{b}",
                f"{b}*r + c < {b}*({a})",
                f"c < {t}*ceiling((1/{t})*{b})",
            ]:
                q("prove", e, facts)
            q("range", f"{b}*r + c", facts)
    rng.shuffle(out)
    return out
