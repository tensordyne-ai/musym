# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Build a self-contained HTML report from an existing benchmark run.

The report compares normalized answers and shows the original claims when raw answer files are available.
"""

import base64
import dataclasses
import datetime
import gzip
import hashlib
import io
import itertools
import json
import lzma
import pathlib

from musym_bench.answers import Answer, classify, full_path, read_invalid, read_setups, total_time
from musym_bench.ports import PORTS
from musym_bench.runner import CORPORA_DIR, FULL_TIMED, KNOWN_CORPORA, UPSTREAM

KNOWN_ANSWERERS: tuple[str, ...] = (
    "musym-low",
    "musym-medium",
    "musym-high",
    "halide",
    "torch",
    "tvm",
    "tvm-z3",
    "z3",
    "musym-core-low",
    "musym-core-medium",
    "upstream",
)
KINDS = {"canon", "prove", "range", "sign"}
ORIGINS = {
    "e2e": "recorded",
    "mlir": "generated",
    "torch": "generated",
    "fuzz": "fuzz",
    **dict.fromkeys(PORTS, "ported"),
}
VERDICTS = {"valid", "invalid", "unknown", "timed out", "unsupported", "nothing claimed"}


STRENGTH_LABELS = {
    "only other decides": "gain",
    "only other folds": "gain",
    "tighter": "gain",
    "only baseline decides": "loss",
    "only baseline folds": "loss",
    "looser": "loss",
    "tighter at one end, looser at the other": "mixed",
    "agree": "equal",
    "both undecided": "equal",
    "equal": "equal",
    "both fold, agree": "equal",
    "neither folds": "equal",
}
# The labels that change when the baseline and the candidate swap sides; every other label stays.
SWAPPED_LABELS = {
    "gain": "loss",
    "loss": "gain",
    "baseline_missing": "candidate_missing",
    "candidate_missing": "baseline_missing",
    "baseline_exactdiv": "candidate_exactdiv",
    "candidate_exactdiv": "baseline_exactdiv",
}


def read_corpus(path: pathlib.Path) -> tuple[list[dict], str]:
    """Read stable one-based query IDs and hash the original uncompressed corpus bytes."""
    raw = path.read_bytes()
    if path.suffix == ".xz":
        raw = lzma.decompress(raw)
    queries = []
    with io.StringIO(raw.decode("utf-8"), newline=None) as source:
        for number, row in enumerate(source, 1):
            columns = row.rstrip("\r\n").split("\t")
            if len(columns) != 4 or columns[0] not in KINDS:
                raise ValueError(f"{path}:{number}: expected kind, calls, query and facts")
            kind, calls, text, facts = columns
            try:
                count = int(calls)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid call count") from error
            if count < 0:
                raise ValueError(f"{path}:{number}: negative call count")
            queries.append(
                {
                    "line": number,
                    "kind": kind,
                    "calls": count,
                    "text": text,
                    "facts": facts.split("\x1f") if facts else [],
                }
            )
    if not queries:
        raise ValueError(f"{path}: empty corpus")
    return queries, hashlib.sha256(raw).hexdigest()


def read_aligned(path: pathlib.Path, queries: list[dict]) -> tuple[list[Answer], str]:
    """Reject truncated, reordered or stale answer files before joining them to queries."""
    answers, headers = [], []
    for physical, row in enumerate(path.read_text().splitlines(), 1):
        if row.startswith("#"):
            headers.append(row)
            continue
        columns = row.split("\t")
        if len(columns) not in (4, 5):
            raise ValueError(f"{path}:{physical}: expected line, kind, nanoseconds, answer and any setups")
        line, kind, nanoseconds, text, *used = columns
        index = len(answers)
        try:
            number, ns = int(line), int(nanoseconds)
            setups = read_setups(*used) if used else ()
        except ValueError as error:
            raise ValueError(f"{path}:{physical}: invalid line ID, timing or setup") from error
        if index >= len(queries) or number != queries[index]["line"] or kind != queries[index]["kind"]:
            raise ValueError(f"{path}:{physical}: line ID/kind does not match corpus position {index + 1}")
        if ns < 0:
            raise ValueError(f"{path}:{physical}: negative timing")
        answers.append(Answer(kind, ns, text, setups))
    if len(answers) != len(queries):
        raise ValueError(f"{path}: incomplete answers: {len(answers)} rows for {len(queries)} queries")
    return answers, "\n".join(headers)


def read_timings(
    path: pathlib.Path, engine: str, queries: list[dict], raw: list[Answer] | None
) -> tuple[list[str], list[Answer] | None, str]:
    """Return available modes, full answers and the full timing header.

    Preserve upstream's placeholder times in the report data but exclude them from comparisons.
    z3 uses the same measurement for both modes.
    """
    if engine == UPSTREAM:
        return [], raw, ""
    if engine not in FULL_TIMED:
        return (["call", "full"] if raw else ["call"]), raw, ""
    if not path.exists():
        return ["call"], None, ""
    if raw is None:
        raise ValueError(f"{path}: full times require the raw .answers file from the same run")
    full, header = read_aligned(path, queries)
    for query, answer, full_answer in zip(queries, raw, full, strict=True):
        if full_answer.text != answer.text:
            raise ValueError(f"{path}: answer on line {query['line']} differs from the raw .answers file")
    return ["call", "full"], full, header


def pair_classes(baseline: Answer, candidate: Answer) -> tuple[str, str | None]:
    """Translate `classify` labels into stable UI labels; gain means candidate stronger."""
    classes = classify(baseline, candidate)
    strength = classes[0].split(": ", 1)[1]
    if strength.startswith("unanswered by "):
        strength = {"both": "both_missing", "baseline": "baseline_missing", "other": "candidate_missing"}[
            strength.removeprefix("unanswered by ")
        ]
    elif "CONFLICT" in strength or strength == "DISJOINT":
        strength = "conflict"
    else:
        if strength not in STRENGTH_LABELS:
            raise ValueError(f"unrecognized benchmark classification: {classes[0]}")
        strength = STRENGTH_LABELS[strength]
    form = None
    if len(classes) > 1:
        if classes[1] == "canon form: equal":
            form = "equal"
        elif "exactdiv" in baseline.text and "exactdiv" not in candidate.text:
            form = "baseline_exactdiv"
        elif "exactdiv" in candidate.text and "exactdiv" not in baseline.text:
            form = "candidate_exactdiv"
        else:
            form = "different"
    return strength, form


def attach_verdict(corpora: dict[str, dict], record: dict) -> bool:
    """Validate a referee record before attaching it to the original claim.

    Returns False for a record whose corpus or answerer the report does not hold.
    """
    required = {"corpus", "answerer", "line", "kind", "answer", "verdict", "rlimit", "comparison", "corpus_sha256"}
    if not isinstance(record, dict) or not required <= record.keys():
        raise ValueError("missing referee fields")
    if record["verdict"] not in VERDICTS or type(record["rlimit"]) is not int or record["rlimit"] < 0:
        raise ValueError("invalid verdict or resource limit")
    if type(record["line"]) is not int or record["line"] < 1:
        raise ValueError("invalid query line")
    if any(
        not isinstance(record[field], str)
        for field in ("corpus", "answerer", "kind", "answer", "comparison", "corpus_sha256")
    ):
        raise ValueError("referee identifiers and claim must be strings")
    corpus = corpora.get(record["corpus"])
    if corpus is None or record["answerer"] not in corpus["answers"]:
        return False
    if record["corpus_sha256"] != corpus["sha256"]:
        raise ValueError("stale referee verdict: corpus SHA256 differs")
    index = record["line"] - 1
    if index >= len(corpus["queries"]):
        raise ValueError("query line is outside the corpus")
    query = corpus["queries"][index]
    answer = corpus["answers"][record["answerer"]][index]
    if query["kind"] != record["kind"] or answer["raw"] != record["answer"]:
        raise ValueError("stale referee verdict: query kind or original answer differs")
    answer["verdicts"].append(record)
    if record["verdict"] == "invalid":
        answer["call"].text = "!invalid"
    return True


def attach_verdicts(corpora: dict[str, dict], paths: list[pathlib.Path], *, allow_unrelated: bool = False) -> int:
    """Keep every referee result and resource limit; reject stale verdicts for loaded answers.

    Returns how many records name a corpus or answerer outside the report. A file with records of which none is
    attached is rejected unless `allow_unrelated`: it belongs to another run or another corpus name.
    """
    skipped = 0
    for path in paths:
        attached = outside = 0
        for number, row in enumerate(path.read_text().splitlines(), 1):
            if not row.strip():
                continue
            try:
                is_attached = attach_verdict(corpora, json.loads(row))
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            attached += is_attached
            outside += not is_attached
        if outside and not attached and not allow_unrelated:
            raise ValueError(f"{path}: none of its {outside} verdicts names a corpus and answerer of the report")
        skipped += outside
    return skipped


def discover_corpora(out: pathlib.Path, engines: list[str]) -> list[str]:
    """Discover corpora with results from the selected, known answerers."""
    found = set()
    for path in out.glob("*.normalized"):
        corpus, _, engine = path.stem.rpartition(".")
        if engine in engines and corpus:
            found.add(corpus)
    return [name for name in KNOWN_CORPORA if name in found] + sorted(found - set(KNOWN_CORPORA))


def load_corpus(out: pathlib.Path, name: str, engines: list[str], invalid: set[tuple[str, str, int]]) -> dict:
    """Join one corpus to its available answerers and original run headers."""
    if pathlib.Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"invalid corpus name: {name!r}")
    paths = {engine: out / f"{name}.{engine}.normalized" for engine in engines}
    if not any(path.exists() for path in paths.values()):
        raise ValueError(f"{name}: no normalized answer files for selected answerers")
    corpus_path = out / f"{name}.tsv"
    if not corpus_path.exists():
        corpus_path = CORPORA_DIR / f"{name}.tsv.xz"
    queries, sha256 = read_corpus(corpus_path)
    corpus = {
        "name": name,
        "origin": ORIGINS.get(name, "unknown"),
        "sha256": sha256,
        "queries": queries,
        "answers": {},
        "headers": {},
        "timings": {},
    }
    for engine, path in paths.items():
        raw_path = out / f"{name}.{engine}.answers"
        if not path.exists():
            if raw_path.exists():
                raise ValueError(f"{name}/{engine}: raw answers exist but normalized answers are missing")
            continue
        normalized, header = read_aligned(path, queries)
        raw, raw_header = read_aligned(raw_path, queries) if raw_path.exists() else (None, header)
        original = raw if raw is not None else normalized
        if any(n.nanoseconds != r.nanoseconds for n, r in zip(normalized, original, strict=True)):
            raise ValueError(f"{path}: timings differ from original answers")
        modes, full, full_header = read_timings(full_path(out, name, engine), engine, queries, raw)
        corpus["timings"][engine] = modes
        rows = []
        for index, answer in enumerate(normalized):
            raw_text = original[index].text
            if (name, engine, queries[index]["line"]) in invalid:
                answer.text = "!invalid"
            rows.append({"call": answer, "full": full[index] if full else None, "raw": raw_text, "verdicts": []})
        corpus["answers"][engine] = rows
        corpus["headers"][engine] = "\n".join(filter(None, [raw_header, full_header]))
    return corpus


def answer_data(row: dict) -> dict:
    """Serialize a query result after applying invalid claims and referee verdicts."""
    answer = row["call"]
    data = {
        "text": answer.text,
        "raw": row["raw"],
        "ns": answer.nanoseconds,
        "setups": [dataclasses.astuple(setup) for setup in answer.setups],
        "verdicts": row["verdicts"],
    }
    if full := row["full"]:
        data["full_ns"] = full.nanoseconds
        data["full_setups"] = [dataclasses.astuple(setup) for setup in full.setups]
    data["supported"] = answer.answered
    return data


def pair_times(
    baseline: dict[str, list[Answer]], candidate: dict[str, list[Answer]], by_kind: dict[str, list[int]]
) -> dict:
    """Sum times for jointly answered queries in each mode both engines recorded."""
    return {
        kind: {"n": len(indices)}
        | {
            mode: [total_time(answers[mode], indices) for answers in (baseline, candidate)]
            for mode in baseline
            if mode in candidate
        }
        for kind, indices in by_kind.items()
    }


def compress_corpus(corpus: dict) -> dict:
    """Compare each pair of answerers once, in answerer order, then compress one independently loadable corpus.

    To reverse a comparison, the browser applies `SWAPPED_LABELS` and swaps the time totals.
    For self-comparisons, it checks whether the engine answered each query.
    """
    answers = corpus["answers"]
    answers_by_timing = {
        engine: {mode: [row[mode] for row in rows] for mode in corpus["timings"][engine]}
        for engine, rows in answers.items()
    }
    kinds = sorted({query["kind"] for query in corpus["queries"]})
    comparisons: dict[str, dict] = {}
    for baseline, candidate in itertools.combinations(answers, 2):
        by_kind: dict[str, list[int]] = {kind: [] for kind in kinds}
        pairs = []
        for index, (left, right) in enumerate(zip(answers[baseline], answers[candidate], strict=True)):
            a, b = left["call"], right["call"]
            pairs.append(pair_classes(a, b))
            if a.answered and b.answered:
                by_kind[a.kind].append(index)
        comparisons.setdefault(baseline, {})[candidate] = {
            "strength": [p[0] for p in pairs],
            "forms": [p[1] for p in pairs],
            "times": pair_times(answers_by_timing[baseline], answers_by_timing[candidate], by_kind),
        }
    rows_by_engine = {engine: [answer_data(row) for row in rows] for engine, rows in answers.items()}
    payload = {**corpus, "answers": rows_by_engine, "comparisons": comparisons}
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    return {
        "name": corpus["name"],
        "origin": corpus["origin"],
        "query_count": len(corpus["queries"]),
        "calls": sum(q["calls"] for q in corpus["queries"]),
        "payload": base64.b64encode(gzip.compress(serialized, mtime=0)).decode("ascii"),
    }


def build_data(  # noqa: PLR0913 -- The named options mirror the CLI.
    out: pathlib.Path,
    *,
    corpora: list[str] | None = None,
    answerers: list[str] | None = None,
    invalid: pathlib.Path | None = None,
    verdicts: list[pathlib.Path] | None = None,
    title: str | None = None,
) -> dict:
    """Load, validate, compare and compress run data for a portable browser report."""
    engines = answerers if answerers is not None else list(KNOWN_ANSWERERS)
    names = corpora if corpora is not None else discover_corpora(out, engines)
    if len(set(names)) != len(names) or len(set(engines)) != len(engines):
        raise ValueError("corpora and answerers must not contain duplicate names")
    unknown = set(engines) - set(KNOWN_ANSWERERS)
    if unknown:
        raise ValueError(f"unknown answerers: {', '.join(sorted(unknown))}")
    invalid_answers = read_invalid(invalid)
    loaded = {name: load_corpus(out, name, engines, invalid_answers) for name in names}
    if not loaded:
        raise ValueError(f"{out}: no complete normalized benchmark data found")
    skipped = attach_verdicts(loaded, verdicts or [])
    used = {engine for corpus in loaded.values() for engine in corpus["answers"]}
    return {
        "schema_version": 1,
        "title": title,
        "skipped_verdicts": skipped,
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "answerers": [engine for engine in engines if engine in used],
        "swapped_labels": SWAPPED_LABELS,
        "corpora": [compress_corpus(corpus) for corpus in loaded.values()],
    }


def render_html(data: dict, template: str) -> str:
    """Embed inert JSON safely, including when user-supplied titles contain HTML."""
    marker = "<!-- REPORT_DATA -->"
    if template.count(marker) != 1:
        raise ValueError("report template must contain exactly one REPORT_DATA marker")
    payload = (
        json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return template.replace(marker, f'<script id="report-data" type="application/json">{payload}</script>')


def write_report(  # noqa: PLR0913  # the named options mirror the command line
    out: pathlib.Path,
    output: pathlib.Path,
    *,
    corpora: list[str] | None,
    answerers: list[str] | None,
    invalid: pathlib.Path | None,
    verdicts: list[pathlib.Path],
    title: str | None,
) -> dict:
    """Writes the report of the run in `out` to `output`, and returns its data."""
    data = build_data(out, corpora=corpora, answerers=answerers, invalid=invalid, verdicts=verdicts, title=title)
    html = render_html(data, pathlib.Path(__file__).with_name("report.html").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return data
