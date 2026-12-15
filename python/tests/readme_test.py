# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Run the Python examples of the package README, so that they cannot drift from the API."""

import contextlib
import io
import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_examples_run_and_print_the_documented_output() -> None:
    text = README.read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    documented = re.search(r"The output is:\n\n```text\n(.*?)```", text, re.DOTALL)
    assert examples
    assert documented is not None

    # The examples share one namespace, in the order in which the README shows them.
    namespace: dict[str, object] = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for example in examples:
            exec(example, namespace)  # noqa: S102 - the README of this package
    assert output.getvalue() == documented.group(1)
