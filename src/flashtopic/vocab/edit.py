"""Edits to a vocabulary file that leave the rest of the file, comments included, as it was."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from flashtopic.vocab.vocabulary import Label, Table, Vocabulary


def _last_line(node) -> int:
    """The last line (0-based) a YAML node's own text is on, without trailing comments."""
    import yaml

    if isinstance(node, yaml.ScalarNode) or node.flow_style or not node.value:
        end = node.end_mark
        return end.line - 1 if end.column == 0 and end.line > node.start_mark.line else end.line
    last = node.value[-1]
    return _last_line(last[1] if isinstance(last, tuple) else last)


def _get(node, key: str):
    return next((v for k, v in node.value if k.value == key), None) if node is not None else None


def _uses_aliases(text: str) -> bool:
    import yaml

    for ev in yaml.parse(text):
        if isinstance(ev, yaml.AliasEvent) or getattr(ev, "anchor", None):
            return True
        if isinstance(ev, yaml.ScalarEvent) and ev.value == "<<" and ev.style is None:  # a merge key
            return True
    return False


def merge_in_file(path: str | Path, table: str, labels: Sequence[str], name: str | None = None) -> Label:
    """Merge ``labels`` of ``table`` into the first of them, in the file: one label with all their
    patterns and examples, at the first one's place, called ``name`` (default: the first label's
    name). The names that go are kept in its ``was``. One label and a ``name`` is a rename.

    Labels with different ``scope`` or ``cue``, and labels that use a shared ``concept``, are not
    merged: ValueError, and the file is left alone."""
    import yaml

    from flashtopic.vocab.plan import merge_same
    from flashtopic.vocab.project import atomic_write

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    d = yaml.safe_load(text)
    if _uses_aliases(text):
        raise ValueError(f"{path} uses YAML anchors, aliases or merge keys (&, *, <<), which this can't edit safely; "
                         "merge the labels by hand")
    labels = list(dict.fromkeys(labels))
    spec = ((d or {}).get("tables") or {}).get(table)
    if spec is None:
        raise ValueError(f"no table {table!r} in {path}")
    have = spec.get("labels") or {}
    if missing := [x for x in labels if x not in have]:
        raise ValueError(f"{table} has no label {', '.join(map(repr, missing))}")
    if len(labels) < 2 and (not name or name == labels[0]):
        raise ValueError("name two or more labels to merge, or one label and a new name")
    new = name or labels[0]
    if new in have and new not in labels:
        raise ValueError(f"{table} already has a label {new!r}; include it in the merge")
    if len(labels) == 1:
        block = have[labels[0]]
        block = {"regex": block} if isinstance(block, str) else dict(block)
        block["was"] = list(dict.fromkeys([labels[0], *(block.get("was") or [])]))
    else:
        if shared := [x for x in labels if isinstance(have[x], dict) and "concept" in have[x]]:
            raise ValueError(f"{', '.join(shared)}: the pattern comes from a shared concept; add the other labels' "
                             "patterns to the concept instead")
        one = Vocabulary.from_dict({"tables": {table: {"labels": {x: have[x] for x in labels}}}})
        for x in labels[1:]:
            a, b = one.tables[table].labels[labels[0]], one.tables[table].labels[x]
            if (a.scope, a.cue, a.within) != (b.scope, b.cue, b.within):
                raise ValueError(f"{labels[0]!r} and {x!r} have a different scope or cue; merge them by hand")
        merged, _, _ = merge_same(one, [labels])
        lab = next(iter(merged.tables[table].labels.values()))
        lab.was = [x for x in dict.fromkeys([*labels, *lab.was]) if x != new]
        block = Vocabulary({table: Table(table, {lab.name: lab})}).to_dict()["tables"][table]["labels"][lab.name]
    block = {"regex": block} if isinstance(block, str) else block
    if new in (block.get("was") or []):
        block["was"] = [x for x in block["was"] if x != new]

    want = {**d, "tables": {**d["tables"], table: {**spec, "labels": {
        (new if k == labels[0] else k): (block if k == labels[0] else v) for k, v in have.items()
        if k == labels[0] or k not in labels}}}}
    lines = text.splitlines(keepends=True)
    try:
        root = yaml.compose(text)
        nodes = {k.value: (k, v) for k, v in _get(_get(_get(root, "tables"), table), "labels").value}
        spans = {x: (nodes[x][0].start_mark.line, _last_line(nodes[x][1])) for x in labels}
    except (AttributeError, TypeError, KeyError, ValueError) as e:
        raise ValueError(f"{path} is laid out in a way this can't edit safely; merge the labels by hand") from e
    k0 = nodes[labels[0]][0]
    pad = " " * k0.start_mark.column
    drop: set[int] = set()
    moved: list[str] = []  # comments of the lines rewritten or removed, kept above the merged label
    for x in labels:
        start, end = spans[x]
        if x != labels[0]:  # the comment lines just above a label that goes are about it
            while start > 0 and lines[start - 1].strip().startswith("#"):
                start -= 1
        own = range(start, end + 1)
        drop.update(own)
        moved += [pad + lines[i].strip() + "\n" for i in own if lines[i].strip().startswith("#")]
    dumped = yaml.safe_dump({new: block}, allow_unicode=True, sort_keys=False, width=1000)
    fresh = moved + [pad + line + "\n" for line in dumped.splitlines()]
    out_lines: list[str] = []
    for i, line in enumerate(lines):
        if i == k0.start_mark.line:
            out_lines += fresh
        if i not in drop:
            out_lines.append(line)
    out = "".join(out_lines)
    try:
        same = yaml.safe_load(out) == want and list(yaml.safe_load(out)["tables"][table]["labels"]) == list(
            want["tables"][table]["labels"])
    except yaml.YAMLError:
        same = False
    if not same:  # inline {a: x, b: y} tables and the like: never guess
        raise ValueError(f"{path} is laid out in a way this can't edit safely; merge the labels by hand")
    atomic_write(path, out)
    return Vocabulary.from_dict({"tables": {table: {"labels": {new: {"regex": ".", **block}}}}}).tables[table].labels[new]
