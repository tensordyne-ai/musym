# Third-party material in the benchmark

`python -m musym_bench corpora` builds each [ported corpus](../README.md#ported-corpora) from the upstream files
and commit listed below. The public repository omits the resulting corpus files.
The port tests in `python/tests/` use fixtures in the upstream file formats, written for these tests.

The SymEngine comparison drivers reproduce the workloads of SymEngine's benchmark programs.
`licenses/` contains unchanged copies of the upstream licences and NOTICE files.

## xla-tests

- Corpus files: `corpora/xla-tests.tsv.xz`, `corpora/xla-tests.upstream.xz`
- Upstream project: XLA, https://github.com/openxla/xla
- Commit: `c7ab5cfd5fbc6b8aa40810aa7d69044e8b61a1ad`
- Upstream files: `xla/hlo/analysis/indexing_map_test.cc`, `xla/hlo/analysis/symbolic_expr_test.cc`
- Upstream copyright notices: Copyright 2023 The OpenXLA Authors. Copyright 2025 The OpenXLA Authors.
- Upstream licence: Apache-2.0, text in `licenses/xla.LICENSE`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.xla` rewrites each expression in the core printer's syntax, states each map's domain
  as relations, and leaves out the cases that [CORPORA.md](../CORPORA.md#xla-tests) lists by reason.

## tinygrad-tests

- Corpus files: `corpora/tinygrad-tests.tsv.xz`, `corpora/tinygrad-tests.upstream.xz`
- Upstream project: tinygrad, https://github.com/tinygrad/tinygrad
- Commit: `5db89dca1e08012bcc6da699fe86898e24ee8027`
- Upstream files: `test/null/test_uop_symbolic.py`, `test/null/test_uop_vmin_vmax.py`,
  `test/null/test_simplify_valid_idx.py`
- Upstream copyright notices: Copyright (c) 2024, the tiny corp
- Upstream licence: MIT, text in `licenses/tinygrad.LICENSE`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.tinygrad` rewrites each expression in the core printer's syntax, states each
  variable's domain and each load's gate as relations, and leaves out the cases that
  [CORPORA.md](../CORPORA.md#tinygrad-tests) lists by reason.

## tvm-tests

- Corpus files: `corpora/tvm-tests.tsv.xz`, `corpora/tvm-tests.upstream.xz`
- Upstream project: TVM-TIRx, https://github.com/apache/tvm-tirx
- Commit: `6569e2a181d686b2e0d1ba36c84786ff7c449c2d`
- Upstream files: `tests/python/sym/test_rewrite_simplify.py`, `tests/python/sym/test_const_int_bound.py`,
  `tests/python/sym/test_canonical_simplify.py`, `tests/python/sym/test_modular_set.py`,
  `tests/python/sym/test_intset.py`, `tests/python/sym/test_simplify.py`, `tests/python/sym/test_z3.py`
- Upstream copyright notices: Copyright 2026-present The Apache Software Foundation
- Upstream licence: Apache-2.0, text in `licenses/tvm-tirx.LICENSE`
- Upstream NOTICE: `licenses/tvm-tirx.NOTICE`
- Translation: `musym_bench.ports.tvm` rewrites each expression in the core printer's syntax, states each test's
  preconditions and analyzer constraints as relations, and leaves out the cases that
  [CORPORA.md](../CORPORA.md#tvm-tests) lists by reason.

## halide-tests

- Corpus files: `corpora/halide-tests.tsv.xz`, `corpora/halide-tests.upstream.xz`
- Upstream project: Halide, https://github.com/halide/Halide
- Commit: `ac9f247583a633bd64e4b828d9bdcd4ffd952ce8`
- Upstream files: `test/correctness/simplify.cpp`, `test/correctness/bounds_internal.cpp`
- Upstream copyright notices:
  Copyright (c) 2012-2020 MIT CSAIL, Google, Facebook, Adobe, NVIDIA CORPORATION, and other contributors.
- Upstream licence: MIT, text in `licenses/halide.LICENSE.txt`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.halide` rewrites each checked expression in the core printer's syntax, states each
  scope, alignment and assumption as relations, and leaves out the cases that [CORPORA.md](../CORPORA.md#halide-tests)
  lists by reason.

## halide-rules

- Corpus files: `corpora/halide-rules.tsv.xz`, `corpora/halide-rules.upstream.xz`
- Upstream project: Halide, https://github.com/halide/Halide
- Commit: `ac9f247583a633bd64e4b828d9bdcd4ffd952ce8`
- Upstream files: `src/Simplify_Add.cpp`, `src/Simplify_And.cpp`, `src/Simplify_Div.cpp`, `src/Simplify_EQ.cpp`,
  `src/Simplify_Exprs.cpp`, `src/Simplify_LT.cpp`, `src/Simplify_Max.cpp`, `src/Simplify_Min.cpp`,
  `src/Simplify_Mod.cpp`, `src/Simplify_Mul.cpp`, `src/Simplify_Not.cpp`, `src/Simplify_Or.cpp`,
  `src/Simplify_Select.cpp`, `src/Simplify_Sub.cpp`
- Upstream copyright notices:
  Copyright (c) 2012-2020 MIT CSAIL, Google, Facebook, Adobe, NVIDIA CORPORATION, and other contributors.
- Upstream licence: MIT, text in `licenses/halide.LICENSE.txt`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.halide_rules` rewrites each rule over symbolic constants in the core printer's syntax,
  states its predicate as relations, and leaves out the cases that
  [CORPORA.md](../CORPORA.md#halide-rules-and-halide-rule-instances) lists by reason.

## halide-rule-instances

- Corpus files: `corpora/halide-rule-instances.tsv.xz`, `corpora/halide-rule-instances.upstream.xz`
- Upstream project: Halide, https://github.com/halide/Halide
- Commit: `ac9f247583a633bd64e4b828d9bdcd4ffd952ce8`
- Upstream files: `src/Simplify_Add.cpp`, `src/Simplify_And.cpp`, `src/Simplify_Div.cpp`, `src/Simplify_EQ.cpp`,
  `src/Simplify_Exprs.cpp`, `src/Simplify_LT.cpp`, `src/Simplify_Max.cpp`, `src/Simplify_Min.cpp`,
  `src/Simplify_Mod.cpp`, `src/Simplify_Mul.cpp`, `src/Simplify_Not.cpp`, `src/Simplify_Or.cpp`,
  `src/Simplify_Select.cpp`, `src/Simplify_Sub.cpp`
- Upstream copyright notices:
  Copyright (c) 2012-2020 MIT CSAIL, Google, Facebook, Adobe, NVIDIA CORPORATION, and other contributors.
- Upstream licence: MIT, text in `licenses/halide.LICENSE.txt`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.halide_rule_instances` rewrites each rule with two assignments of literal constants in
  the core printer's syntax, states its predicate as relations, and leaves out the cases that
  [CORPORA.md](../CORPORA.md#halide-rules-and-halide-rule-instances) lists by reason.

## jax-tests

- Corpus files: `corpora/jax-tests.tsv.xz`, `corpora/jax-tests.upstream.xz`
- Upstream project: JAX, https://github.com/jax-ml/jax
- Commit: `32e8ad87647d9863d1c1ebf1ab23674bafc2213b`
- Upstream files: `tests/shape_poly_test.py`
- Upstream copyright notices: Copyright 2020 The JAX Authors.
- Upstream licence: Apache-2.0, text in `licenses/jax.LICENSE`
- Upstream NOTICE: none in the upstream repository
- Translation: `musym_bench.ports.jax` rewrites each dimension expression of the test class `DimExprTest` in the core
  printer's syntax, states each variable's domain and each scope's constraints as relations, and leaves out the cases
  that [CORPORA.md](../CORPORA.md#jax-tests) lists by reason.

## SymEngine comparison

- Files: `symengine/Harness.hpp`, `symengine/MusymSuite.cpp`, `symengine/SymEngineSuite.cpp`
- Upstream project: SymEngine, https://github.com/symengine/symengine
- Commit: `b0921c47d9a8f5683c95fc34fdf0047d1505dc78`
- Upstream files: `benchmarks/add1.cpp`, `benchmarks/bench.cpp`, `benchmarks/expand1.cpp`,
  `benchmarks/expand2.cpp`, `benchmarks/expand6.cpp`, `benchmarks/matrix_add1.cpp`,
  `benchmarks/matrix_add2.cpp`, `benchmarks/matrix_mul1.cpp`, `benchmarks/matrix_mul2.cpp`,
  `benchmarks/symbench.cpp`, `symengine/dense_matrix.cpp`
- Upstream copyright notices: Copyright (c) 2013-2017 SymEngine Development Team
- Upstream licence: MIT, text in `licenses/symengine.LICENSE`. The file also covers SymEngine components
  unused by the drivers.
- Upstream NOTICE: none in the upstream repository
- Translation: both drivers construct each program's operands and perform its operations, one with musym and
  one with SymEngine. They time the same part of each program. `hermite` in `SymEngineSuite.cpp` follows
  `symbench.cpp`, the matrix operands in `Harness.hpp` are upstream's, and the matrix loops in
  `MusymSuite.cpp` follow `dense_matrix.cpp`.
