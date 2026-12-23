# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); before 1.0, a minor version may break the API.

## [0.3.0] - Unreleased

### Added

- The benchmark in [`bench`](bench/README.md). It compares answers and query times with Halide, PyTorch, TVM and z3 on
  corpora that it builds from other projects' tests and rewrite rules, and checks the claims with z3.

### Changed

- The reasoner now uses equalities such as `s == a*b` to bound quotients, remainders and products containing `s`.
  At every effort level, it proves `floordiv(s, a) == b` and `mod(s, a) == 0` wherever they are defined.
  `floordiv(s, a) - b` has the range [0, 0] and the canonical form 0.
- The shared library's SONAME is `libmusym.so.0.3`, and the CMake package rejects `find_package(musym 0.2)`.
  Request version 0.3, then recompile and relink C++ consumers.

## [0.2.0] - 2026-12-15

### Added

- The Python package `musym` in `python`: `SymInt`, `SymPredicate`, `SymEnv`, `QueryFacts` and the reasoning queries,
  with type stubs. One wheel for Linux on x86-64 serves CPython 3.12 and later; other platforms build from source.

### Changed

- The shared library's SONAME is `libmusym.so.0.2`, and the CMake package rejects `find_package(musym 0.1)`. Relink
  C++ consumers and request version 0.2.

### Fixed

- Clang 18 cannot build musym, though 0.1.0 listed it as supported. CMake now checks for `std::expected` and
  rejects Clang 18 at configure time with an error that lists the required version. The minimum versions are
  GCC 14, Clang 19 and Apple Clang 17.
- The tests now link with Clang on Linux AArch64 and build with libc++ before version 20 (Apple Clang 17 or
  Clang 19 with libc++).
- libmusym now exports only symbols whose mangled names contain `5musym`. In 0.1.0, it also exported symbols
  from statically linked dependencies such as ISL, GMP and fmt. Other libraries in the same process could bind
  to those symbols instead of their own copies.

## [0.1.0] - 2026-12-14

First public release.

### Added

- `SymInt` and `SymPredicate`: symbolic integers and relations, with explicit floor, ceiling, truncating and exact
  division.
- `SymEnv` scopes of mutable facts, and immutable `QueryFacts` snapshots for reasoning.
- Canonicalization, three-valued proof, range analysis and finite differences under facts, at a selectable reasoning
  effort.
- The core: integer expressions normalized and interned during construction, with reasoning under explicit facts.
- A CMake build with fmt, ISL and Catch2, an installed CMake package (`find_package(musym)`, target `musym::musym`),
  and subproject builds through `add_subdirectory` or `FetchContent`.
