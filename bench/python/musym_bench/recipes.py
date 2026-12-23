# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Generate mlir and torch queries and translate upstream tests at each port's pinned commit.

To keep queries and upstream answers identical across checkouts, `build` checks each uncompressed
file against its recorded SHA-256 before installation. See "Corpus" in bench/CORPORA.md.
"""

import lzma
import pathlib
import subprocess
import tempfile

from musym_bench import mlir_corpus, runner, torch_corpus
from musym_bench.corpus import write_corpus
from musym_bench.ports import PORTS, base

GENERATORS = {"mlir": mlir_corpus.gen, "torch": torch_corpus.gen}
SEED = 1
# Excludes the recordings, which cannot be reproduced.
BUILDABLE_CORPORA = [*GENERATORS, *PORTS]
# SHA-256 of the uncompressed files, independent of compression settings.
DIGESTS = {
    "mlir.tsv": "adc1b0353d158d8a0e373f96572fa3ef77f8d3831f3e96f9ab35f178cf78bfa7",
    "torch.tsv": "6d8dfd186f842e3240faaa66bc783386d7557fd84115862dc7e2922cd838b8a7",
    "xla-tests.tsv": "8bac38f2c22c05b335b69d9c2b4b0382d48af46f9101a600669bdd02d998fd56",
    "xla-tests.upstream": "0e1b394eb0f6ecfe9235eda023fdd786f846712f27e8a24a16fe31285b6562d5",
    "tinygrad-tests.tsv": "2aea19bfb27813c28346f0230638a1f4e596a4d6ce30629da8e9f82a49e96aac",
    "tinygrad-tests.upstream": "1c213349819b800044157f5df61d560e20cc81eb2bcc6c78ce8fc6d4cf17a1e8",
    "tvm-tests.tsv": "27524a04792eaa99a2de8705f96e13f4dee90b95aaac3c170e22010a2642ad3a",
    "tvm-tests.upstream": "dfda9be5a04fbf3a7f61752a1cb9839457540239dda4065101b6175a1032cfdd",
    "halide-tests.tsv": "b8df470d8a8f463f97120f06087e7ec89a06aaa8df64b0a8f2a1bf60c5904396",
    "halide-tests.upstream": "9fd167ac299cdd68d91de0c3b0918e138a920f46d8d0bd82aa1dc946c0a1f577",
    "halide-rules.tsv": "c4b408f27a89c0c4abc230b996ef912e3ca451f7b8068b11d420f3045904aa76",
    "halide-rules.upstream": "61ec28db81e913a956ab31923addb9877d3de9deb9dad0ef36ac66353c23af16",
    "halide-rule-instances.tsv": "ce34144b752380c49522366feed699f61957cefdfe7ceac82c4f6be82cdbf03f",
    "halide-rule-instances.upstream": "ef814def3f9fc21a883acf15cb842a76d50541a13958b6b30b3d1b163dc6cc87",
    "jax-tests.tsv": "795e92b8e571f0d6bd30fec3d09daacaba70a262b333b2cf636be6f26c098276",
    "jax-tests.upstream": "1959f94e189ff0a0aac00da844d4624cb61dc7cc29cff79ce26c2642b18fed3e",
}


class RecipeError(RuntimeError):
    """Git failed, a digest did not match or an existing file differs from the rebuilt one."""


def git(repository: pathlib.Path, *arguments: str) -> None:
    """Include the failed Git command and its stderr in RecipeError."""
    command = ["git", "-C", str(repository), *arguments]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603  # fixed Git commands
    except FileNotFoundError as error:
        raise RecipeError("git is not installed") from error
    except subprocess.CalledProcessError as error:
        raise RecipeError(f"{' '.join(command)} failed:\n{error.stderr}") from error


def fetch(provenance: base.Provenance, checkout: pathlib.Path) -> None:
    """Check out only the files this port reads. Ports at the same commit share a repository.

    Fetch the commit without file contents so Git can download the requested files on demand.
    """
    if not checkout.exists():
        checkout.mkdir(parents=True)
        git(checkout, "init", "--quiet")
        git(checkout, "remote", "add", "origin", provenance.repository)
        git(checkout, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", provenance.commit)
    git(checkout, "checkout", "--quiet", provenance.commit, "--", *provenance.files)


def build(name: str, scratch: pathlib.Path) -> list[pathlib.Path]:
    """Return the query file and, for a port, the upstream answers. Reject either file on a SHA-256 mismatch."""
    out = scratch / "out"
    out.mkdir(exist_ok=True)
    if name in GENERATORS:
        files = [out / f"{name}.tsv"]
        write_corpus(GENERATORS[name](SEED), files[0])
    else:
        port = PORTS[name]
        checkout = scratch / port.provenance.commit
        fetch(port.provenance, checkout)
        base.write_port(port, checkout, out)
        files = [base.corpus_path(out, name), base.upstream_path(out, name)]
    for file in files:
        digest = base.sha256(file)
        if digest != DIGESTS[file.name]:
            raise RecipeError(f"{file.name}: SHA-256 mismatch (expected {DIGESTS[file.name]}, got {digest})")
    return files


def install(names: list[str]) -> list[str]:
    """Install missing files and return one status line per file.

    Compare existing files after decompression. Raise RecipeError on a mismatch without overwriting the file.
    """
    lines = []
    with tempfile.TemporaryDirectory() as scratch:
        for name in names:
            for file in build(name, pathlib.Path(scratch)):
                target = runner.CORPORA_DIR / f"{file.name}.xz"
                content = file.read_bytes()
                if not target.exists():
                    target.write_bytes(lzma.compress(content, preset=9))
                    lines.append(f"{file.name}: written to {target}")
                elif lzma.decompress(target.read_bytes()) == content:
                    lines.append(f"{file.name}: matches {target}")
                else:
                    raise RecipeError(f"{target} differs from the rebuilt {file.name}")
    return lines
