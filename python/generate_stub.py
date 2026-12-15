# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Generate the type stub musym/_musym.pyi from the installed extension module.

Run it with a Python environment that has musym and nanobind installed. With --check, compare the generated stub with
the one in the source tree instead of writing it, and fail if they differ.
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

PYTHON_DIR = pathlib.Path(__file__).resolve().parent
STUB = PYTHON_DIR / "musym" / "_musym.pyi"
PATTERNS = PYTHON_DIR / "stubgen-patterns.txt"
LICENSE_HEADER = "# SPDX-License-Identifier: Apache-2.0\n# Copyright (c) 2026 Tensordyne, Inc.\n\n"


def generate() -> str:
    """Return the stub that nanobind.stubgen generates for musym._musym, after the license header."""
    with tempfile.TemporaryDirectory() as tmp:
        output = pathlib.Path(tmp) / "_musym.pyi"
        # Run outside the source tree, which would otherwise shadow the installed package on sys.path.
        subprocess.run(  # noqa: S603
            [sys.executable, "-m", "nanobind.stubgen", "-q", "-m", "musym._musym", "-p", PATTERNS, "-o", output],
            check=True,
            cwd=tmp,
        )
        return LICENSE_HEADER + output.read_text()


def main() -> int:
    """Write the stub, or with --check compare it with the stub in the source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the stub in the source tree differs")
    check = parser.parse_args().check
    stub = generate()
    if not check:
        STUB.write_text(stub)
        return 0
    if STUB.read_text() == stub:
        return 0
    sys.stderr.write(f"{STUB} differs from the generated stub. Run {pathlib.Path(__file__).name} to update it.\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
