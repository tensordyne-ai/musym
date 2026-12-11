# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); before 1.0, a minor version may break the API.

## [0.1.0] - Unreleased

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
