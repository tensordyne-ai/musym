# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test corpus generation, digest checks and a port from a local Git repository."""

import hashlib
import lzma
import pathlib
import shutil
import subprocess

import pytest
from musym_bench import recipes, runner
from musym_bench.corpus import write_corpus
from musym_bench.ports import PORTS, base

CORPUS = "range\t1\tx\t0 <= x\n"


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def local_port(repository: pathlib.Path) -> base.Port:
    """Include an unrelated file to detect a checkout of the entire repository."""
    repository.mkdir()
    (repository / "tests.txt").write_text("0 <= x\n")
    (repository / "other.txt").write_text("not read\n")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    for arguments in (["init", "--quiet"], ["add", "."], [*identity, "commit", "--quiet", "--message", "sample"]):
        subprocess.run(["git", "-C", str(repository), *arguments], check=True)  # noqa: S603, S607  # local test repo
    head = ["git", "-C", str(repository), "rev-parse", "HEAD"]
    commit = subprocess.run(head, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603  # as above

    def cases(checkout: pathlib.Path) -> list[base.Case]:
        assert not (checkout / "other.txt").exists()
        fact = (checkout / "tests.txt").read_text().strip()
        return [base.Case("tests.txt", 1, "test", (base.Query("range", "x", (fact,), "0,inf"),))]

    files = {"tests.txt": base.sha256(repository / "tests.txt")}
    return base.Port("sample", base.Provenance("Sample", str(repository), commit, files, "MIT", "nobody", ()), cases)


@pytest.fixture
def corpus_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Register the local port and its digests with an empty corpus directory."""
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    corpora = tmp_path / "corpora"
    corpora.mkdir()
    monkeypatch.setattr(runner, "CORPORA_DIR", corpora)
    monkeypatch.setitem(recipes.PORTS, "sample", local_port(tmp_path / "repository"))
    monkeypatch.setitem(recipes.DIGESTS, "sample.tsv", sha256(CORPUS.encode()))
    monkeypatch.setitem(recipes.DIGESTS, "sample.upstream", sha256(b"0,inf\n"))
    return corpora


def test_install_writes_missing_files_and_checks_existing_files(corpus_dir: pathlib.Path) -> None:
    assert [line.split(":")[1].split()[0] for line in recipes.install(["sample"])] == ["written", "written"]
    assert lzma.decompress((corpus_dir / "sample.tsv.xz").read_bytes()).decode() == CORPUS
    assert lzma.decompress((corpus_dir / "sample.upstream.xz").read_bytes()) == b"0,inf\n"
    assert [line.split(":")[1].split()[0] for line in recipes.install(["sample"])] == ["matches", "matches"]


def test_install_rejects_archive_and_digest_mismatches(
    corpus_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (corpus_dir / "sample.tsv.xz").write_bytes(lzma.compress(b"other\n"))
    with pytest.raises(recipes.RecipeError, match="differs from the rebuilt"):
        recipes.install(["sample"])
    (corpus_dir / "sample.tsv.xz").unlink()
    monkeypatch.setitem(recipes.DIGESTS, "sample.tsv", sha256(b"other\n"))
    with pytest.raises(recipes.RecipeError, match="SHA-256 mismatch"):
        recipes.install(["sample"])
    assert not list(corpus_dir.iterdir())


def test_fetch_failure_names_the_command(tmp_path: pathlib.Path) -> None:
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    missing = base.Provenance("Missing", str(tmp_path / "none"), "0" * 40, {}, "MIT", "nobody", ())
    with pytest.raises(recipes.RecipeError, match=r"git .* fetch .* failed"):
        recipes.fetch(missing, tmp_path / "checkout")


@pytest.mark.parametrize("name", recipes.GENERATORS)
def test_generated_corpus_matches_recorded_digest(name: str, tmp_path: pathlib.Path) -> None:
    write_corpus(recipes.GENERATORS[name](recipes.SEED), tmp_path / "corpus.tsv")
    assert base.sha256(tmp_path / "corpus.tsv") == recipes.DIGESTS[f"{name}.tsv"]


def test_digests_cover_all_recipes_and_match_local_files() -> None:
    names = [f"{name}.tsv" for name in recipes.BUILDABLE_CORPORA] + [f"{name}.upstream" for name in PORTS]
    assert sorted(recipes.DIGESTS) == sorted(names)
    for name in names:
        file = runner.CORPORA_DIR / f"{name}.xz"
        if file.exists():
            assert sha256(lzma.decompress(file.read_bytes())) == recipes.DIGESTS[name], name


@pytest.mark.skipif(
    not runner.REQUIRE_CORPUS_DATA, reason="corpora and expected answers are optional without internal/"
)
def test_expected_answers_and_corpora_are_complete() -> None:
    corpora = {f"{corpus}.tsv.xz" for corpus in runner.KNOWN_CORPORA} | {f"{port}.upstream.xz" for port in PORTS}
    assert {path.name for path in runner.CORPORA_DIR.glob("*.xz")} == corpora
    expected = {f"{corpus}.{answerer}.xz" for corpus in runner.KNOWN_CORPORA for answerer in runner.ANSWERERS}
    assert {path.name for path in runner.EXPECTED_DIR.glob("*.xz")} == expected
