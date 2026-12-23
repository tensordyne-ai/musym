# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Generates a hypothetical PyTorch ShapeEnv workload of dynamic-shape guards.

Queries use size symbols with guards that exclude one, products of sizes for flattening, equalities binding derived
sizes, and padding to multiples, with few facts per query. Write the corpus with
`python -m musym_bench generate torch OUT`.
"""

import random

from musym_bench.corpus import Query, integers

ALIGN = [2, 4, 8, 16, 32, 64, 128]


def gen(seed: int) -> list[Query]:  # noqa: C901  # one flat generator keeps the query and RNG order
    """The dynamic-shape guard queries, generated and shuffled from `seed`."""
    rng = random.Random(seed)  # noqa: S311  # seeded, reproducible corpus
    out: list[Query] = []

    def q(k: str, e: str, f: list[str]) -> None:
        out.append((k, e, sorted(set(f))))

    for _trial in range(400):
        syms = [f"s{i}" for i in range(rng.randint(2, 5))]
        facts = []
        for s in syms:
            facts.append(f"2 <= {s}" if rng.random() < 0.7 else f"1 <= {s}")  # non-one guard or positive size
            if rng.random() < 0.3:
                facts.append(f"{s} <= {rng.choice([64, 128, 512, 2048, 8192, 65536])}")
        facts += integers(*syms)
        a, b = syms[0], syms[1]
        m = rng.choice(ALIGN)
        derived = []
        if rng.random() < 0.5:
            facts.append(f"s9 == {a}*{b}")
            derived.append("s9")
        # Add a divisibility fact only when it is satisfiable under b's upper bound.
        upper = [int(x.split(" <= ")[1]) for x in facts if x.startswith(f"{b} <= ")]
        if rng.random() < 0.4 and (not upper or upper[0] >= m):
            facts.append(f"0 == mod({b}, {m})")
        if rng.random() < 0.3:
            facts.append(f"s8 == {m}*{b}")
            derived.append("s8")
        if rng.random() < 0.2 and len(syms) > 2:
            facts.append(f"{a} <= {syms[2]}")
        facts += integers(*derived)
        prod = f"{a}*{b}"
        c = syms[2] if len(syms) > 2 else b
        for e in [
            prod,
            f"{a}*{b}*{c}",
            f"{m}*floor((1/{m})*{b})",
            f"{m}*ceiling((1/{m})*{b}) - {b}",
            f"max(1, {a})",
            f"min({b}, 512)",
            f"floor((1/{a})*({prod}))",
            f"mod({prod}, {a})",
            f"-1 + {prod} - ({prod} - 1)",
            f"floor((1/2)*{b})",
            f"max({a}, {b})",
            f"{prod} - s9",
            f"floor((1/{m})*({b} + {m - 1}))",
            f"{b} - mod({b}, {m})",
            f"{a}*({b} + 1) - {prod}",
            f"floor((1/{b})*s9)" if "s9" in derived else f"floor((1/{b})*({prod}))",
            f"{m}*floor((1/{m})*(s8))" if "s8" in derived else f"mod({m}*{b}, {m})",
        ]:
            q("canon", e, facts)
        for e in [
            f"1 < {a}",
            f"0 < {prod}",
            f"{prod} == s9",
            f"0 == mod({b}, {m})",
            f"{b} <= 512",
            f"{a} != 1",
            f"{a}*{b} <= {a}*{c}",
            f"{m}*floor((1/{m})*{b}) == {b}",
            f"{a} <= {prod}",
            f"ceiling((1/128)*{b}) <= 64",
            f"0 < {a}*{b}*{c}",
            f"{prod} != 1",
            f"{a} == {b}",
            "1 < s9" if "s9" in derived else f"1 < {prod}",
            f"{b} < {m}*ceiling((1/{m})*{b}) + 1",
            f"mod({b}, {m}) < {m}",
            f"0 <= {b} - mod({b}, {m})",
            f"{a} < {prod}",
            f"floor((1/{a})*s9) == {b}" if "s9" in derived else f"floor((1/{a})*({prod})) == {b}",
        ]:
            q("prove", e, facts)
        for e in [
            prod,
            f"floor((1/{m})*{b})",
            f"{b} - mod({b}, {m})",
            f"max(1, {a})",
            f"{m}*ceiling((1/{m})*{b}) - {b}",
            a,
        ]:
            q("range", e, facts)
        # Also model a shape environment that omits integrality declarations.
        generic_facts = [x for x in facts if not x.startswith("Contains(")]
        for e in [f"1 < {a}", f"0 < {prod}", f"{a} <= {prod}"]:
            q("prove", e, generic_facts)
    rng.shuffle(out)
    return out
