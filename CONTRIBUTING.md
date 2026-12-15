# Contributing to musym

**For now, musym takes issues, not pull requests.** This repository is a read-only mirror of the tree where musym is
developed, so a pull request cannot be merged here yet. A fix or a feature that an issue leads to arrives with a later
update of the mirror.

We would like to open the repository to pull requests once outside changes can flow back into the development tree.
There is no date for that. Until then, an issue is the way to get a change in.

## Reporting a bug

Open an issue with:

- the musym version or commit, the compiler, and how ISL was built (IMath or GMP);
- for the Python package, the Python version and whether you installed a wheel or built from source;
- the expressions and facts involved, as text or as the code that builds them;
- the reasoning effort;
- the answer you got and the answer you expected.

A wrong answer is the most serious kind of bug: a proof of something false, a range that excludes a value the
expression can take, or a canonical form with a different value. Say so in the issue title.

## Proposing a change

Open an issue that describes the use case before you write code. Post only code that you own or may submit on its
owner's behalf. Unless you say otherwise, such code is a contribution under the [Apache License 2.0](LICENSE), as
section 5 of the license describes.

## Reporting a vulnerability

Do not open a public issue. Follow [SECURITY.md](SECURITY.md).
