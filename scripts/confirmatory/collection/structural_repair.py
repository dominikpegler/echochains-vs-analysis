"""Opt-in structural repairs for malformed joint-list responses.

The frozen parser accepts four narrow breaks only when the caller enables the
repair hook: a unique near-miss list key, a missing closing string delimiter,
a missing quote in the ``text`` key, and unescaped inner ASCII quotes.  The
functions here only propose candidate texts; the caller must validate each
candidate with the frozen ``parse_joint_response`` and accept it only when it
yields exactly ``k`` non-empty candidates.  No candidate text is changed.

The default generator behavior is unchanged; ``--repair-structural`` turns the
hook on for a resume.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Iterator


def close_missing_delimiter(line: str) -> str:
    """Add the ASCII closing quote a text value is missing."""
    match = re.match(r"^(.*?)(\s*[}\],]*\s*)$", line)
    if match is None:
        return line
    body, suffix = match.group(1), match.group(2)
    body = body.rstrip()
    if not body or body.endswith('"'):
        return line
    return body + '"' + suffix


def escape_inner_quotes(line: str) -> str:
    """Escape ASCII quotes that are content, keeping JSON delimiters."""
    out: list[str] = []
    index = 0
    in_string = False
    while index < len(line):
        char = line[index]
        if not in_string:
            out.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char == "\\":
            out.append(char)
            if index + 1 < len(line):
                out.append(line[index + 1])
                index += 2
            else:
                index += 1
            continue
        if char == '"':
            following = next((c for c in line[index + 1:] if not c.isspace()), "")
            if following in ",}]:":  # end of the string value
                out.append('"')
                in_string = False
            else:
                out.append('\\"')
            index += 1
            continue
        out.append(char)
        index += 1
    if in_string:
        out.append('"')
    return "".join(out)


def edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, lchar in enumerate(left, 1):
        current = [i]
        for j, rchar in enumerate(right, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (lchar != rchar),
            ))
        previous = current
    return previous[-1]


def nearest_list_key(text: str, expected: str) -> str | None:
    """The unique near-miss key holding a list of text objects, if any."""
    try:
        obj = json.loads(text, strict=False)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or expected in obj:
        return None
    near: list[str] = []
    for key, value in obj.items():
        if not isinstance(value, list):
            continue
        if not all(isinstance(item, dict) and "text" in item for item in value):
            continue
        if edit_distance(str(key), expected) <= 2:
            near.append(str(key))
    return near[0] if len(near) == 1 else None


def _line_search(text: str) -> Iterator[tuple[str, str]]:
    lines = text.splitlines()
    indexes = [i for i, line in enumerate(lines) if '"text"' in line]
    if not indexes or len(indexes) > 8:
        return
    options: list[list[tuple[str, str]]] = []
    for i in indexes:
        line = lines[i]
        variants: list[tuple[str, str]] = [(line, "none")]
        if '"probability"' not in line:
            closed = close_missing_delimiter(line)
            if closed != line:
                variants.append((closed, "close"))
        escaped = escape_inner_quotes(line)
        if escaped != line:
            variants.append((escaped, "escape"))
        options.append(variants)
    for combo in itertools.product(*options):
        trial = list(lines)
        for i, (value, _) in zip(indexes, combo):
            trial[i] = value
        kinds = {kind for _, kind in combo if kind != "none"}
        if kinds == {"close"}:
            repair_class = "missing_delimiter"
        elif kinds == {"escape"}:
            repair_class = "quote_escape"
        elif kinds:
            repair_class = "mixed"
        else:
            continue
        yield "\n".join(trial), repair_class


def candidate_repairs(raw: str, expected_key: str) -> Iterator[tuple[str, str]]:
    """Yield (candidate_text, class) in increasing order of intervention."""
    bases: list[tuple[str, str | None]] = [(raw, None)]
    near = nearest_list_key(raw, expected_key)
    if near is not None:
        bases.append((re.sub(rf'"{re.escape(near)}"(\s*:)',
                             rf'"{expected_key}"\1', raw, count=1),
                      "key_rename"))
    if '"text:' in raw:
        bases.append((raw.replace('"text:', '"text":'), "key_quote"))
    if near is not None and '"text:' in raw:
        renamed = re.sub(rf'"{re.escape(near)}"(\s*:)',
                         rf'"{expected_key}"\1', raw, count=1)
        bases.append((renamed.replace('"text:', '"text":'),
                      "key_rename+key_quote"))

    seen: set[str] = set()
    for base, base_class in bases:
        if base in seen:
            continue
        seen.add(base)
        if base_class is not None:
            yield base, base_class
        for repaired, line_class in _line_search(base):
            yield repaired, (line_class if base_class is None
                             else f"{base_class}+{line_class}")
