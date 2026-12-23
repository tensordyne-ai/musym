# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

r"""Tokenize C++ test files and split them into tests and statements for corpus translation.

The tokenizer drops comments and character literals, and knows string literals (raw strings too), names, integers and
single-character punctuation: enough to find calls and their arguments, not to parse C++. A string token holds the
string's value: a raw string as written, an ordinary one with the escapes `\n`, `\t`, `\r`, `\0`, `\\`, `\"` and `\'`
decoded. Any other escape raises PortError.
"""

import bisect
import dataclasses
import re

from musym_bench.ports.base import PortError

TOKEN = re.compile(
    r"""(?P<space>\s+)
      | (?P<comment>//[^\n]*|/\*.*?\*/)
      | R"(?P<delimiter>[^(\s"]*)\((?P<raw>.*?)\)(?P=delimiter)"
      | "(?P<string>(?:[^"\\\n]|\\.)*)"
      | '(?:[^'\\\n]|\\.)*'
      | (?P<name>[A-Za-z_]\w*)
      | (?P<number>\d+)
      | (?P<punctuation>.)""",
    re.DOTALL | re.VERBOSE,
)
BRACKETS = {"(": ")", "{": "}", "[": "]"}
ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'"}


@dataclasses.dataclass(frozen=True)
class Token:
    """A C++ token: `kind` is name, number, string or punctuation; a string's `text` is its value."""

    kind: str
    text: str
    line: int


def unescape(literal: str, line: int) -> str:
    """The value of the ordinary string literal `literal` on `line`; a PortError names an escape not in ESCAPES."""

    def value(match: re.Match[str]) -> str:
        if match[1] not in ESCAPES:
            raise PortError(f"line {line}: string escape \\{match[1]} is not read")
        return ESCAPES[match[1]]

    return re.sub(r"\\(.)", value, literal)


def tokens(source: str) -> list[Token]:
    """The tokens of a C++ source, without comments; adjacent string literals stay separate tokens."""
    line_starts = [0] + [match.end() for match in re.finditer("\n", source)]
    result = []
    for match in TOKEN.finditer(source):
        line = bisect.bisect_right(line_starts, match.start())
        if match["raw"] is not None:
            result.append(Token("string", match["raw"], line))
        elif match["string"] is not None:
            result.append(Token("string", unescape(match["string"], line), line))
        elif match["name"] is not None:
            result.append(Token("name", match["name"], line))
        elif match["number"] is not None:
            result.append(Token("number", match["number"], line))
        elif match["punctuation"] is not None:
            result.append(Token("punctuation", match["punctuation"], line))
    return result


def closing(source: list[Token], start: int) -> int:
    """The index of the bracket that closes the one at `start`; a PortError if none does."""
    depth = 0
    for index in range(start, len(source)):
        token = source[index]
        if token.kind != "punctuation":
            continue
        if token.text in BRACKETS:
            depth += 1
        elif token.text in BRACKETS.values():
            depth -= 1
            if depth == 0:
                return index
    raise PortError(f"line {source[start].line}: unclosed {source[start].text}")


def tests(source: list[Token], macro: str) -> list[tuple[str, int, list[Token]]]:
    """The name, line and body tokens of each `MACRO(Fixture, Name) { ... }` test, in file order."""
    found = []
    index = 0
    while index < len(source):
        token = source[index]
        if token.kind == "name" and token.text == macro and index + 1 < len(source) and source[index + 1].text == "(":
            end = closing(source, index + 1)
            names = [t.text for t in source[index + 2 : end] if t.kind == "name"]
            if end + 1 < len(source) and source[end + 1].text == "{" and names:
                body_end = closing(source, end + 1)
                found.append((names[-1], token.line, source[end + 2 : body_end]))
                index = body_end
        index += 1
    return found


def statements(body: list[Token]) -> list[list[Token]]:
    """The statements of a test body, without their semicolons; a `for` or `if` with its block is one statement."""
    result, current, depth = [], [], 0
    for index, token in enumerate(body):
        if token.kind == "punctuation" and token.text in "({[":
            depth += 1
        elif token.kind == "punctuation" and token.text in ")}]":
            depth -= 1
        if token.text == ";" and token.kind == "punctuation" and depth == 0:
            if current:
                result.append(current)
            current = []
            continue
        current.append(token)
        following = body[index + 1].text if index + 1 < len(body) else ";"
        if token.text == "}" and token.kind == "punctuation" and depth == 0 and following not in (";", ")", ","):
            result.append(current)
            current = []
    if current:
        result.append(current)
    return result


def arguments(source: list[Token], start: int) -> list[list[Token]]:
    """The comma-separated arguments of the call whose `(` is at `start`."""
    end = closing(source, start)
    result, current, depth = [], [], 0
    for token in source[start + 1 : end]:
        if token.kind == "punctuation" and token.text in "({[":
            depth += 1
        elif token.kind == "punctuation" and token.text in ")}]":
            depth -= 1
        if token.text == "," and token.kind == "punctuation" and depth == 0:
            result.append(current)
            current = []
            continue
        current.append(token)
    if current or result:
        result.append(current)
    return result


def enclosing_call(source: list[Token], index: int) -> str:
    """The name of the innermost call around `source[index]`, skipping template arguments; empty when there is none."""
    depth = 0
    for position in range(index - 1, -1, -1):
        token = source[position]
        if token.kind != "punctuation":
            continue
        if token.text in ")}]":
            depth += 1
        elif token.text in "({[":
            if depth:
                depth -= 1
                continue
            if token.text != "(":
                continue
            before = position - 1
            if before >= 0 and source[before].text == ">":  # template arguments: `f<T>(...)`
                while before >= 0 and source[before].text != "<":
                    before -= 1
                before -= 1
            if before >= 0 and source[before].kind == "name":
                return source[before].text
    return ""


def tokens_with_operators(source: str, operators: tuple[str, ...]) -> list[Token]:
    """The tokens of a C++ source as `tokens` reads them, with each of `operators`, such as `<=` or `&&`, one token.

    Punctuation tokens that touch in the source and spell one of `operators` are merged, longest operator first.
    """
    found = tokens(source)
    # The span of each match that `tokens` turns into a token: every match but spaces, comments and characters.
    spans = [match.span() for match in TOKEN.finditer(source) if match.lastgroup not in (None, "space", "comment")]
    if len(spans) != len(found):
        raise PortError(f"{len(found)} tokens, {len(spans)} spans")
    longest = max((len(operator) for operator in operators), default=1)
    result = []
    index = 0
    while index < len(found):
        for size in range(min(longest, len(found) - index), 1, -1):
            group = found[index : index + size]
            touching = all(spans[index + k][1] == spans[index + k + 1][0] for k in range(size - 1))
            spelled = "".join(token.text for token in group)
            if touching and all(token.kind == "punctuation" for token in group) and spelled in operators:
                result.append(Token("punctuation", spelled, group[0].line))
                index += size
                break
        else:
            result.append(found[index])
            index += 1
    return result
