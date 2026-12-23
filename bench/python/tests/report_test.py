# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the report's classifications, joins of run files, referee provenance and command line."""

import base64
import gzip
import hashlib
import json
import lzma
import pathlib
import re
import subprocess
import sys

import pytest
from musym_bench import report

# kind, baseline, candidate, candidate strength, canonical form compatibility.
CASES = [
    ("prove", "Indeterminate", "True", "gain", None),
    ("prove", "True", "Indeterminate", "loss", None),
    ("range", "0,10", "5,15", "mixed", None),
    ("range", "0,10", "11,15", "conflict", None),
    ("sign", "NonNegative", "Positive", "gain", None),
    ("prove", "!unsupported", "True", "baseline_missing", None),
    ("prove", "True", "!error", "candidate_missing", None),
    ("prove", "!unsupported", "!unparsed", "both_missing", None),
    ("canon", "x", "y", "equal", "different"),
    ("canon", "x", "exactdiv(x, 2)", "equal", "candidate_exactdiv"),
    ("canon", "x", "5", "gain", "different"),
    ("canon", "1", "2", "conflict", "different"),
    ("prove", "True", "False", "conflict", None),
    ("range", "0,10", "0,10", "equal", None),
    ("range", "!missing-facts,!missing-facts", "0,10", "baseline_missing", None),
    ("range", "0,10", "!missing-facts,!not-integral", "candidate_missing", None),
    ("range", "!missing-facts,10", "0,10", "gain", None),
]


def decode(data: dict, index: int = 0) -> dict:
    """Decode exactly the per-corpus transport used by the browser."""
    return json.loads(gzip.decompress(base64.b64decode(data["corpora"][index]["payload"])))


@pytest.fixture
def out(tmp_path: pathlib.Path) -> pathlib.Path:
    """A complete miniature run with raw and normalized claims."""
    rows = [f"{kind}\t{index * 2}\tx < {index}\t0 <= x\x1fx <= 20\n" for index, (kind, *_) in enumerate(CASES, 1)]
    (tmp_path / "sample.tsv").write_text("".join(rows))
    for engine, column in (("musym-low", 1), ("musym-medium", 2)):
        answers = [f"{index}\t{case[0]}\t{index * 10}\t{case[column]}\n" for index, case in enumerate(CASES, 1)]
        for suffix in ("answers", "normalized"):
            (tmp_path / f"sample.{engine}.{suffix}").write_text(
                f"# {engine}; repeat=3; scope=query\n" + "".join(answers)
            )
    return tmp_path


def verdict_file(out: pathlib.Path, *records: dict) -> pathlib.Path:
    """Write referee output in the documented JSONL format."""
    path = out / "verdicts.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    return path


def verdict(out: pathlib.Path, **overrides: object) -> dict:
    """One real candidate claim from the run, with identifying provenance."""
    return {
        "corpus": "sample",
        "corpus_sha256": hashlib.sha256((out / "sample.tsv").read_bytes()).hexdigest(),
        "answerer": "musym-medium",
        "line": 1,
        "kind": "prove",
        "answer": "True",
        "verdict": "valid",
        "rlimit": 1000,
        "comparison": "other: prove: only other decides",
        **overrides,
    }


def test_template_describes_every_known_answerer() -> None:
    """The engine list of the page has one entry per known answerer."""
    template = pathlib.Path(report.__file__).with_name("report.html").read_text()
    assert sorted(re.findall(r'data-engine="([^"]+)"', template)) == sorted(report.KNOWN_ANSWERERS)


def test_dash_patterns_distinguish_answerers_with_the_same_color() -> None:
    template = pathlib.Path(report.__file__).with_name("report.html").read_text()
    dashes = re.search(r"const seriesDashes = \[(.*)\];", template)
    assert dashes is not None
    patterns = re.findall(r'"([^"]*)"', dashes[1])
    assert len(set(patterns)) == len(patterns) >= len(report.KNOWN_ANSWERERS)


def test_classifications_and_transport(out: pathlib.Path) -> None:
    """The report preserves the classes of `classify` once per answerer pair, facts, calls and timings."""
    data = report.build_data(out)
    assert data["schema_version"] == 1
    assert data["answerers"] == ["musym-low", "musym-medium"]
    assert data["corpora"][0]["query_count"] == len(CASES)
    assert data["corpora"][0]["calls"] == sum(range(1, len(CASES) + 1)) * 2
    corpus = decode(data)
    assert corpus["queries"][0] == {
        "line": 1,
        "kind": "prove",
        "calls": 2,
        "text": "x < 1",
        "facts": ["0 <= x", "x <= 20"],
    }
    pair = corpus["comparisons"]["musym-low"]["musym-medium"]
    assert pair["strength"] == [case[3] for case in CASES]
    assert pair["forms"] == [case[4] for case in CASES]
    assert list(corpus["comparisons"]) == ["musym-low"]
    assert list(corpus["comparisons"]["musym-low"]) == ["musym-medium"]
    assert data["swapped_labels"] == report.SWAPPED_LABELS
    assert corpus["sha256"] == hashlib.sha256((out / "sample.tsv").read_bytes()).hexdigest()
    assert corpus["headers"]["musym-low"] == "# musym-low; repeat=3; scope=query"
    assert corpus["answers"]["musym-low"][0]["ns"] == 10
    assert corpus["answers"]["musym-low"][0]["raw"] == "Indeterminate"
    for engine, column in (("musym-low", 1), ("musym-medium", 2)):
        assert [row["supported"] for row in corpus["answers"][engine]] == [
            report.Answer(case[0], 0, case[column]).answered for case in CASES
        ]
    # gzip's timestamp is zero, so rendering identical inputs only changes generated_at.
    assert data["corpora"][0]["payload"] == report.build_data(out)["corpora"][0]["payload"]


def test_setups_reach_the_browser(out: pathlib.Path) -> None:
    """Each answer carries the setups it uses, so that the page can count each once; a malformed one is rejected."""
    for suffix in ("answers", "normalized"):
        path = out / f"sample.musym-low.{suffix}"
        path.write_text(path.read_text().replace("Indeterminate\n", "Indeterminate\tparse@1:3,prepare@1:4\n", 1))
    rows = decode(report.build_data(out))["answers"]["musym-low"]
    assert (rows[0]["raw"], rows[0]["setups"]) == ("Indeterminate", [["parse", 1, 3], ["prepare", 1, 4]])
    assert rows[1]["setups"] == []
    path.write_text(path.read_text().replace("prepare@1:4", "prepare@1"))
    with pytest.raises(ValueError, match="invalid line ID, timing or setup"):
        report.build_data(out)


def test_full_times_reach_the_browser(out: pathlib.Path) -> None:
    """The report preserves zero times, shared setups and both headers. z3 uses one time for both modes."""
    call = (out / "sample.musym-low.answers").read_text()
    full = re.sub(r"^(\d+\t\w+\t)(\d+)", lambda m: f"{m[1]}{int(m[2]) * 3}", call, flags=re.MULTILINE)
    full = full.replace("\t30\tIndeterminate\n", "\t0\tIndeterminate\tparse@1:7\n").replace("scope=query", "full")
    (out / "sample.musym-low.full.answers").write_text(full)
    for suffix in ("answers", "normalized"):
        (out / f"sample.z3.{suffix}").write_text(call)
    corpus = decode(report.build_data(out))
    low = corpus["answers"]["musym-low"]
    assert (low[0]["ns"], low[0]["full_ns"], low[0]["full_setups"]) == (10, 0, [["parse", 1, 7]])
    assert (low[1]["ns"], low[1]["full_ns"], low[1]["full_setups"]) == (20, 60, [])
    assert "full_ns" not in corpus["answers"]["musym-medium"][0]
    assert all(row["full_ns"] == row["ns"] for row in corpus["answers"]["z3"])
    assert corpus["headers"]["musym-low"] == "# musym-low; repeat=3; scope=query\n# musym-low; repeat=3; full"
    assert corpus["timings"] == {"musym-low": ["call", "full"], "musym-medium": ["call"], "z3": ["call", "full"]}


def test_pair_times_count_each_setup_once(tmp_path: pathlib.Path) -> None:
    """Count zero times and shared setups even when the query that includes the setup cost is excluded."""
    (tmp_path / "t.tsv").write_text("prove\t1\tx < 5\t0 <= x\nprove\t1\tx < 2\t0 <= x\nprove\t1\ty < 1\t\n")
    files = {
        "musym-low": "1\tprove\t10\tTrue\tprepare@1:5\n2\tprove\t20\tIndeterminate\tprepare@1:5\n3\tprove\t0\tTrue\n",
        "musym-low.full": "1\tprove\t110\tTrue\tparse@1:50,prepare@1:5\n"
        "2\tprove\t120\tIndeterminate\tparse@1:50,prepare@1:5\n3\tprove\t0\tTrue\n",
        "musym-medium": "1\tprove\t100\t!unsupported\n2\tprove\t200\tTrue\n3\tprove\t300\tTrue\n",
        "z3": "1\tprove\t1000\tTrue\n2\tprove\t2000\tTrue\n3\tprove\t3000\tTrue\n",
        "upstream": "1\tprove\t0\tTrue\n2\tprove\t0\tTrue\n3\tprove\t0\tTrue\n",
    }
    for name, rows in files.items():
        for suffix in ("answers",) if name.endswith(".full") else ("answers", "normalized"):
            (tmp_path / f"t.{name}.{suffix}").write_text(f"# {name}\n{rows}")
    corpus = decode(report.build_data(tmp_path))
    times = {pair: corpus["comparisons"]["musym-low"][pair]["times"] for pair in ("musym-medium", "z3", "upstream")}
    # musym-medium cannot answer line 1. Add musym-low's 5 ns setup on line 1 to its 20 ns on line 2.
    assert times["musym-medium"] == {"prove": {"n": 2, "call": [25, 500]}}
    assert times["z3"] == {"prove": {"n": 3, "call": [30, 6000], "full": [230, 6000]}}
    assert times["upstream"] == {"prove": {"n": 3}}
    assert corpus["timings"]["upstream"] == []


def test_full_times_need_raw_answers(out: pathlib.Path) -> None:
    """Normalized answers alone cannot verify the answers in .full.answers."""
    raw = out / "sample.musym-low.answers"
    (out / "sample.musym-low.full.answers").write_text(raw.read_text())
    raw.unlink()
    with pytest.raises(ValueError, match=r"require the raw \.answers file"):
        report.build_data(out)


@pytest.mark.parametrize(
    ("malform", "message"),
    [
        pytest.param(lambda text: text.replace("1\tprove\t10", "2\tprove\t10", 1), "line ID/kind", id="line ID"),
        pytest.param(lambda text: text.replace("\tIndeterminate\n", "\tTrue\n", 1), "line 1 differs", id="answer"),
    ],
)
def test_full_times_must_align(out: pathlib.Path, malform: object, message: str) -> None:
    """Query IDs, kinds and answers must match between .full.answers and .answers."""
    full = malform((out / "sample.musym-low.answers").read_text())  # ty: ignore[not-callable]
    (out / "sample.musym-low.full.answers").write_text(full)
    with pytest.raises(ValueError, match=message):
        report.build_data(out)


@pytest.mark.parametrize(("kind", "baseline", "candidate"), [case[:3] for case in CASES])
def test_swapping_sides_swaps_labels(kind: str, baseline: str, candidate: str) -> None:
    """The reverse comparison equals the stored one with `SWAPPED_LABELS` applied, as the browser derives it."""
    forward = report.pair_classes(report.Answer(kind, 0, baseline), report.Answer(kind, 0, candidate))
    reverse = report.pair_classes(report.Answer(kind, 0, candidate), report.Answer(kind, 0, baseline))
    strength, form = forward
    assert reverse == (report.SWAPPED_LABELS.get(strength, strength), form and report.SWAPPED_LABELS.get(form, form))


def test_invalid_masking_retains_claim_and_all_verdicts(out: pathlib.Path) -> None:
    """Invalid dominates even when a later check returns valid at a different limit."""
    verdicts = verdict_file(out, verdict(out, verdict="invalid"), verdict(out, rlimit=2000))
    corpus = decode(report.build_data(out, verdicts=[verdicts]))
    answer = corpus["answers"]["musym-medium"][0]
    assert (answer["text"], answer["raw"]) == ("!invalid", "True")
    assert not answer["supported"]
    assert [v["rlimit"] for v in answer["verdicts"]] == [1000, 2000]
    assert corpus["comparisons"]["musym-low"]["musym-medium"]["strength"][0] == "candidate_missing"
    # Lines 2 and 13 still count, including the conflicting answers on line 13.
    assert corpus["comparisons"]["musym-low"]["musym-medium"]["times"]["prove"] == {"n": 2, "call": [150, 150]}
    invalid = out / "invalid.tsv"
    invalid.write_text("sample\tmusym-low\t9\n")
    masked = decode(report.build_data(out, invalid=invalid))
    assert masked["answers"]["musym-low"][8]["text"] == "!invalid"
    assert masked["comparisons"]["musym-low"]["musym-medium"]["forms"][8] is None


def test_verdict_matches_raw_not_normalized_claim(out: pathlib.Path) -> None:
    """Canonical normalization may change a claim's text; referee provenance uses raw text."""
    path = out / "sample.musym-medium.answers"
    path.write_text(path.read_text().replace("1\tprove\t10\tTrue", "1\tprove\t10\t1 == 1"))
    verdicts = verdict_file(out, verdict(out, answer="1 == 1"))
    answer = decode(report.build_data(out, verdicts=[verdicts]))["answers"]["musym-medium"][0]
    assert answer["text"] == "True"
    assert answer["raw"] == "1 == 1"
    verdicts = verdict_file(out, verdict(out))
    with pytest.raises(ValueError, match="stale referee verdict"):
        report.build_data(out, verdicts=[verdicts])


def test_verdicts_outside_the_report(out: pathlib.Path) -> None:
    """A verdict of another corpus or answerer is skipped and counted; a file of only such verdicts is rejected."""
    other = verdict(out, corpus="another")
    assert report.build_data(out, verdicts=[verdict_file(out, verdict(out), other)])["skipped_verdicts"] == 1
    with pytest.raises(ValueError, match="none of its 2 verdicts"):
        report.build_data(out, verdicts=[verdict_file(out, other, verdict(out, answerer="halide"))])


def test_verdict_rejects_changed_corpus_with_same_claim(out: pathlib.Path) -> None:
    """Changing a fact invalidates prior checks even when IDs, kinds and answers match."""
    verdicts = verdict_file(out, verdict(out))
    path = out / "sample.tsv"
    path.write_text(path.read_text().replace("0 <= x", "1 <= x", 1))
    with pytest.raises(ValueError, match="corpus SHA256 differs"):
        report.build_data(out, verdicts=[verdicts])
    record = verdict(out)
    del record["corpus_sha256"]
    with pytest.raises(ValueError, match="missing referee fields"):
        report.build_data(out, verdicts=[verdict_file(out, record)])


@pytest.mark.parametrize(
    "changes", [{"kind": "canon"}, {"line": 1000}, {"line": 0}, {"verdict": "yes"}, {"rlimit": "1000"}]
)
def test_stale_or_malformed_verdicts_fail(out: pathlib.Path, changes: dict) -> None:
    """Reject incorrect query IDs, kinds and unchecked verdict labels."""
    with pytest.raises(ValueError):  # noqa: PT011  # each change fails with a message of its own
        report.build_data(out, verdicts=[verdict_file(out, verdict(out, **changes))])


@pytest.mark.parametrize(
    "malform",
    [
        pytest.param(lambda text: text.replace("1\tprove\t10", "2\tprove\t10", 1), id="line ID"),
        pytest.param(lambda text: text.replace("1\tprove\t10", "1\trange\t10", 1), id="kind"),
        pytest.param(lambda text: "\n".join(text.splitlines()[:-1]) + "\n", id="missing answer"),
        pytest.param(lambda text: text + "15\tprove\t10\tTrue\n", id="extra answer"),
        pytest.param(lambda text: text.replace("1\tprove\t10", "1\tprove\t-1", 1), id="negative time"),
        pytest.param(lambda text: text.replace("1\tprove\t10", "1\tprove\t11", 1), id="time differs from raw"),
    ],
)
def test_alignment_is_strict(out: pathlib.Path, malform: object) -> None:
    """Physical answer order, one-based IDs, kinds and completeness all matter."""
    path = out / "sample.musym-medium.normalized"
    path.write_text(malform(path.read_text()))  # ty: ignore[not-callable]
    with pytest.raises(ValueError):  # noqa: PT011  # each malformation fails with a message of its own
        report.build_data(out)


def test_raw_answers_must_align(out: pathlib.Path) -> None:
    """A raw answer file must match the normalized one line by line."""
    raw = out / "sample.musym-medium.answers"
    raw.write_text(raw.read_text().replace("1\tprove\t10", "2\tprove\t10", 1))
    with pytest.raises(ValueError, match="line ID/kind"):
        report.build_data(out)


def test_missing_engine_and_raw_fallback(out: pathlib.Path) -> None:
    """Sparse engine coverage is allowed, but partially written runs are rejected."""
    (out / "sample.musym-medium.answers").unlink()
    corpus = decode(report.build_data(out))
    assert corpus["answers"]["musym-medium"][0]["raw"] == "True"
    (out / "sample.musym-medium.normalized").unlink()
    (out / "sample.halide-before.normalized").write_text("stale experiment, not a benchmark answerer")
    assert report.build_data(out)["answerers"] == ["musym-low"]
    (out / "sample.musym-medium.answers").write_text("# incomplete\n")
    with pytest.raises(ValueError, match="normalized answers are missing"):
        report.build_data(out)
    with pytest.raises(ValueError, match="no normalized answer"):
        report.build_data(out, corpora=["sample"], answerers=["z3"])


def test_discovery_uses_selected_answerers(out: pathlib.Path) -> None:
    """Implicit selection skips other engines' corpora; explicit missing coverage fails."""
    (out / "only-z3.tsv").write_text("prove\t1\tx == x\t\n")
    (out / "only-z3.z3.normalized").write_text("# z3\n1\tprove\t10\tTrue\n")
    assert [c["name"] for c in report.build_data(out)["corpora"]] == ["only-z3", "sample"]
    selected = report.build_data(out, answerers=["musym-low"])
    assert [c["name"] for c in selected["corpora"]] == ["sample"]
    assert selected["answerers"] == ["musym-low"]
    with pytest.raises(ValueError, match="only-z3: no normalized answer files"):
        report.build_data(out, corpora=["only-z3"], answerers=["musym-low"])


def test_fallback_corpus_and_no_data(out: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run need not copy the repository corpus, but it must contain actual answers."""
    corpus = out / "sample.tsv"
    original_hash = hashlib.sha256(corpus.read_bytes()).hexdigest()
    fallback = out / "corpora"
    fallback.mkdir()
    with lzma.open(fallback / "sample.tsv.xz", "wt") as target:
        target.write(corpus.read_text())
    corpus.unlink()
    monkeypatch.setattr(report, "CORPORA_DIR", fallback)
    data = report.build_data(out)
    assert data["corpora"][0]["query_count"] == len(CASES)
    assert decode(data)["sha256"] == original_hash
    empty = out / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no complete normalized"):
        report.build_data(empty)


def test_json_embedding_cannot_close_script(out: pathlib.Path) -> None:
    """Treat arbitrary titles and corpus expressions as text, even when they contain HTML."""
    title = '</script><script>alert("x")</script>\u2028&'
    data = report.build_data(out, title=title)
    html = report.render_html(data, "<html><!-- REPORT_DATA --></html>")
    assert html.count("</script>") == 1
    embedded = re.search(r'type="application/json">(.*?)</script>', html)
    assert embedded is not None
    assert json.loads(embedded.group(1))["title"] == title
    with pytest.raises(ValueError, match="exactly one"):
        report.render_html(data, "<!-- REPORT_DATA --><!-- REPORT_DATA -->")


def test_command_writes_html_and_reports_failure(out: pathlib.Path) -> None:
    """`python -m musym_bench report` writes the page, and fails on a malformed run without a traceback."""
    target = out / "html" / "report.html"
    command = [sys.executable, "-m", "musym_bench", "report", str(out), "-o", str(target)]
    result = subprocess.run([*command, "--title", "Portable test"], capture_output=True, text=True, check=False)  # noqa: S603  # this package's command line
    assert result.returncode == 0, result.stderr
    assert f"{len(CASES)} queries" in result.stdout
    embedded = re.search(r'type="application/json">(.*?)</script>', target.read_text())
    assert embedded is not None
    data = json.loads(embedded.group(1))
    assert data["title"] == "Portable test"
    assert decode(data)["queries"][0]["line"] == 1
    failure = subprocess.run([*command, "--corpora", "absent"], capture_output=True, text=True, check=False)  # noqa: S603  # this package's command line
    assert failure.returncode != 0
    assert "no normalized answer files" in failure.stderr
    assert "Traceback" not in failure.stderr
