# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Build query corpora, compare reasoning engines, and check their answers. See bench/TOOLS.md for examples."""

import argparse
import json
import lzma
import multiprocessing
import pathlib
import sys

from musym_bench import pareto, recipes, referee, report, runner, table
from musym_bench.answers import CorpusMismatchError, read_invalid
from musym_bench.corpus import RecordingError, merge_recordings, write_corpus
from musym_bench.ports import PORTS, base


def parser() -> argparse.ArgumentParser:  # noqa: PLR0915  # one block per command
    """The command-line parser, one subcommand per command."""
    result = argparse.ArgumentParser(prog="python -m musym_bench", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    corpora = commands.add_parser(
        "corpora", help="rebuild generated and ported corpora, verify digests and add missing files"
    )
    corpora.add_argument(
        "--corpora",
        nargs="+",
        default=recipes.BUILDABLE_CORPORA,
        choices=recipes.BUILDABLE_CORPORA,
        metavar="NAME",
        help=f"select corpora by name (default: all). Choices: {', '.join(recipes.BUILDABLE_CORPORA)}",
    )
    generate = commands.add_parser("generate", help="write a generated corpus")
    generate.add_argument("generator", choices=recipes.GENERATORS)
    generate.add_argument("out", type=pathlib.Path)
    generate.add_argument("--seed", type=int, default=recipes.SEED)
    run = commands.add_parser("run", help="answer the corpora, normalize the answers and print the table")
    run.add_argument("tool", help="the musym-bench executable")
    table_command = commands.add_parser("table", help="print the table again from the answers in OUT")
    bless = commands.add_parser("bless", help="record or update expected answers in expected/")
    bless.add_argument("tool", help="the musym-bench executable")
    for sub in (run, table_command):
        sub.add_argument("out", type=pathlib.Path)
    for sub in (run, table_command, bless):
        sub.add_argument("--answerers", nargs="+", default=runner.ANSWERERS)
        sub.add_argument("--corpora", nargs="+", default=runner.CORPORA, choices=runner.KNOWN_CORPORA)
        sub.add_argument("--invalid", type=pathlib.Path, help="answers known to be invalid: corpus, answerer, line")
    run.add_argument("--repeat", type=int, default=3)
    compare = commands.add_parser("compare", help="print every class for two normalized answer files")
    compare.add_argument("baseline", type=pathlib.Path)
    compare.add_argument("other", type=pathlib.Path)
    check = commands.add_parser("referee", help="check stronger claims, conflicts and differing forms with z3")
    check.add_argument("corpus", type=pathlib.Path)
    check.add_argument("baseline", type=pathlib.Path)
    check.add_argument("other", type=pathlib.Path)
    check.add_argument("--every", type=int, default=0, help="also check every K-th other claim")
    check.add_argument("--rlimit", type=int, default=10_000_000, help="z3 resource limit per claim, about 2 s")
    check.add_argument("--jobs", type=int, default=multiprocessing.cpu_count())
    check.add_argument("--jsonl", type=pathlib.Path, help="write every checked claim and verdict as JSONL")
    merge = commands.add_parser("merge", help="merge the files musym records with MUSYM_RECORD=PREFIX")
    merge.add_argument("prefix")
    merge.add_argument("out", type=pathlib.Path)
    page = commands.add_parser("report", help="write a self-contained HTML report of the answers in OUT")
    page.add_argument("out", type=pathlib.Path)
    page.add_argument("-o", "--output", required=True, type=pathlib.Path)
    page.add_argument("--corpora", nargs="+")
    page.add_argument("--answerers", nargs="+", choices=report.KNOWN_ANSWERERS)
    page.add_argument("--invalid", type=pathlib.Path)
    page.add_argument("--verdicts", action="append", default=[], type=pathlib.Path)
    page.add_argument("--title", help="page heading for this run")
    comparison = commands.add_parser("pareto", help="compare answer strength and time on the ported corpora")
    comparison.add_argument("out", type=pathlib.Path, help="directory containing benchmark results")
    comparison.add_argument("--corpora", nargs="+", default=list(PORTS), choices=PORTS)
    comparison.add_argument(
        "--verdicts",
        action="append",
        required=True,
        type=pathlib.Path,
        help="JSON Lines file from referee --jsonl (repeat for each file)",
    )
    comparison.add_argument(
        "--json", type=pathlib.Path, help="write scores, time ratios and query counts, combined and by corpus, as JSON"
    )
    port = commands.add_parser("port", help="translate a peer's test suite into a corpus and the peer's answers")
    port.add_argument("name", choices=PORTS)
    port.add_argument("checkout", type=pathlib.Path, help="the upstream checkout at the pinned commit")
    port.add_argument("out", type=pathlib.Path)
    port.add_argument("--update", action="store_true", help="also save the compressed files and licences in corpora/")
    port.add_argument("--list-skipped", action="store_true", help="print each skipped case")
    return result


def write_port(args: argparse.Namespace) -> None:
    """Write queries and upstream answers, then report coverage and compare the copies in corpora/.

    A missing or different file, including a licence, gives exit status 1 unless `--update` replaces the copies.
    """
    port = PORTS[args.name]
    coverage = base.write_port(port, args.checkout, args.out)
    lines = base.coverage_lines(port.name, coverage)
    if args.list_skipped:
        lines += [
            f"  {c.file}:{c.line} {c.test}: {c.skipped}{f' ({c.detail})' if c.detail else ''}"
            for c in coverage.skipped_cases
        ]
    copies = [(base.corpus_path(args.out, port.name), runner.CORPORA_DIR / f"{port.name}.tsv.xz", True)]
    copies.append((base.upstream_path(args.out, port.name), runner.CORPORA_DIR / f"{port.name}.upstream.xz", True))
    for upstream in port.provenance.licenses:
        copy = base.license_path(runner.CORPORA_DIR / "licenses", port.provenance, upstream)
        copies.append((args.checkout / upstream, copy, False))
    differs = False
    for source, target, compressed in copies:
        if args.update:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(lzma.compress(source.read_bytes(), preset=9) if compressed else source.read_bytes())
            lines.append(f"{source.name}: written to {target}")
            continue
        content = target.read_bytes() if target.exists() else None
        same = content is not None and (lzma.decompress(content) if compressed else content) == source.read_bytes()
        differs |= not same
        lines.append(f"{source.name}: {'matches' if same else 'DIFFERS from' if content else 'no'} {target}")
    print("\n".join(lines))  # noqa: T201  # command-line summary
    if differs:
        sys.exit(1)


def write_report(args: argparse.Namespace) -> None:
    """Writes the HTML report and prints its size; exits with the message of a malformed file, without a traceback."""
    try:
        data = report.write_report(
            args.out,
            args.output,
            corpora=args.corpora,
            answerers=args.answerers,
            invalid=args.invalid,
            verdicts=args.verdicts,
            title=args.title,
        )
    except (OSError, ValueError, lzma.LZMAError) as error:
        sys.exit(f"report: {error}")
    count = sum(corpus["query_count"] for corpus in data["corpora"])
    print(  # noqa: T201  # command-line summary
        f"Wrote {args.output} ({len(data['corpora'])} corpora, {count:,} queries, {len(data['answerers'])} answerers)"
    )
    if data["skipped_verdicts"]:
        print(f"{data['skipped_verdicts']:,} verdicts skipped: their corpus or answerer is not in the report")  # noqa: T201


def write_pareto(args: argparse.Namespace) -> None:
    """Print the Pareto table and optionally write JSON. Report input errors without a traceback."""
    try:
        data = pareto.analyse(args.out, args.corpora, args.verdicts)
    except (OSError, ValueError, lzma.LZMAError) as error:
        sys.exit(f"pareto: {error}")
    print(pareto.markdown(data))  # noqa: T201  # command-line report
    if args.json:
        args.json.write_text(json.dumps(data, indent=1) + "\n")


def dispatch(args: argparse.Namespace) -> None:  # noqa: C901, PLR0912  # one branch per command
    """Runs the command that `args` names."""
    if args.command == "corpora":
        print("\n".join(recipes.install(args.corpora)))  # noqa: T201  # command-line summary
    elif args.command == "generate":
        count = write_corpus(recipes.GENERATORS[args.generator](args.seed), args.out)
        print(f"{count} queries")  # noqa: T201  # command-line summary
    elif args.command == "run":
        runner.run(args.tool, args.out, args.answerers, args.corpora, args.repeat)
        table.print_table(args.out, args.answerers, args.corpora, read_invalid(args.invalid))
    elif args.command == "table":
        table.print_table(args.out, args.answerers, args.corpora, read_invalid(args.invalid))
    elif args.command == "compare":
        table.print_classes(args.baseline, args.other)
    elif args.command == "referee":
        checked = referee.check(args.corpus, (args.baseline, args.other), args.every, args.rlimit, args.jobs)
        if args.jsonl:
            referee.write_jsonl(args.jsonl, args.corpus, (args.baseline, args.other), checked, args.rlimit)
        labels, _claims, verdicts = checked
        referee.print_verdicts(labels, verdicts)
        if invalid := verdicts.count("invalid"):
            sys.exit(f"invalid claims: {invalid}")
    elif args.command == "report":
        write_report(args)
    elif args.command == "pareto":
        write_pareto(args)
    elif args.command == "bless":
        runner.bless(args.tool, args.answerers, args.corpora)
    elif args.command == "port":
        write_port(args)
    elif args.command == "merge":
        queries, recordings = merge_recordings(args.prefix, args.out)
        print(f"{queries} queries from {recordings} recordings")  # noqa: T201  # command-line summary


def main() -> None:
    """Runs the command given on the command line.

    Exits with the message of a failed tool, of answer files that are missing or of different corpora, or of claims the
    referee finds invalid.
    """
    command_line = parser()
    args = command_line.parse_args()
    if args.command in ("run", "table", "bless") and not args.corpora:
        command_line.error("No corpora found. Run `python -m musym_bench corpora` to build them.")
    if args.command in ("run", "table"):
        # Each answerer once: the report keys its tables on the answerer names.
        args.answerers = list(dict.fromkeys(args.answerers))
        if len(args.answerers) < 2:
            command_line.error("--answerers needs a baseline and at least one other")
    try:
        dispatch(args)
    except (
        CorpusMismatchError,
        RecordingError,
        table.MissingAnswersError,
        runner.ToolError,
        base.PortError,
        recipes.RecipeError,
    ) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
