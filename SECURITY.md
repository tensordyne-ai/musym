# Security policy

**Report a vulnerability privately, not in a public issue.** Use "Report a vulnerability" on the Security tab of this
repository. The report is visible only to the maintainers.

A vulnerability is a defect that an attacker can use through input that musym accepts, such as expression text that
makes the parser read or write memory out of bounds. A wrong answer without such an effect is a bug: report it as a
regular issue, as [CONTRIBUTING.md](CONTRIBUTING.md) describes.

**An expression that exhausts time or memory is not a vulnerability.** musym is not hardened against input chosen for
that. Some expressions cost far more than their size suggests: products of sums nested many times, a `min` or `max` of
very many arguments, and text that repeats a shared subexpression at each use. musym also keeps every expression it has
built for the lifetime of the process. A program that takes expressions from an untrusted source must limit their size
and run musym under its own time and memory limits. Report such an input as a regular issue.

Before 1.0, only the latest release receives security fixes.
