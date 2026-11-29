"""Turn the 5e SRD (flowing prose with headings) into self-contained passages.

The unit of retrieval is a *section*: one heading plus the paragraphs that
follow it, up to the next heading. That is how a game master looks things up
("Initiative", "Conditions", "Disadvantage") — a named block, not an arbitrary
slice. A section longer than ``max_chars`` is split into consecutive passage
groups, each repeating the heading so every passage stays self-contained.

Heading detection covers the SRD's real markup: markdown ``#`` lines, numbered
sections (``2.1 Making a Character``), chapter/appendix/part banners, and
standalone Title-Case lines (``Initiative``). Wrapped lines are merged into
whole paragraphs first, so overflow splits land between paragraphs, never
mid-sentence.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_HEADING_MD = re.compile(r"^\s*#{1,6}\s+(.*\S)\s*$")
_HEADING_NUM = re.compile(r"^\s*\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z].{2,60}\s*$")
_HEADING_KW = re.compile(r"^\s*(CHAPTER|APPENDIX|PART)\s+[A-Z0-9].{0,40}\s*$", re.IGNORECASE)
_HEADING_TITLE = re.compile(r"[A-Z][A-Za-z0-9'’\-]*(?:\s+[A-Za-z0-9'’&/,()\-]{1,30}){0,4}")


@dataclass(frozen=True)
class Passage:
    """One self-contained retrieval unit."""

    text: str
    chunk_id: str
    doc_id: str
    heading: str
    order: int
    meta: dict = field(default_factory=dict)


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 70:
        return False
    if _HEADING_MD.match(s) or _HEADING_NUM.match(s) or _HEADING_KW.match(s):
        return True
    # standalone short Title-Case line with no trailing sentence punctuation
    return (
        len(s) <= 40
        and s[0].isupper()
        and s[-1] not in ".!?;:,"
        and bool(_HEADING_TITLE.fullmatch(s))
    )


def _heading_text(line: str) -> str:
    m = _HEADING_MD.match(line.strip())
    return m.group(1).strip() if m else line.strip()


def _split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Return ``(heading, [paragraph, ...])`` blocks, paragraphs whole."""
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    paras: list[str] = []
    cur: list[str] = []

    def close_para() -> None:
        nonlocal cur
        if cur:
            paras.append(" ".join(cur))
            cur = []

    def close_section() -> None:
        close_para()
        if paras or heading:
            sections.append((heading, list(paras)))
        paras.clear()

    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if _is_heading(line):
            close_section()
            heading = _heading_text(line)
        elif line:
            cur.append(line)
        else:
            close_para()
    close_section()
    return sections


def _passage(text: str, doc_id: str, heading: str, order: int) -> Passage:
    cid = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return Passage(text=text, chunk_id=cid, doc_id=doc_id, heading=heading, order=order)


def chunk_text(
    text: str, doc_id: str, max_chars: int = 1400, min_chars: int = 60
) -> list[Passage]:
    """Split ``text`` into passages; no input paragraph is ever lost."""
    passages: list[Passage] = []
    order = 0
    for heading, paras in _split_sections(text):
        buf: list[str] = []
        size = 0

        def emit(group: list[str], _heading: str = heading) -> None:
            nonlocal order
            part = "\n\n".join(group).strip()
            full = (_heading + "\n\n" + part).strip() if _heading else part
            if len(full) >= min_chars:
                passages.append(_passage(full, doc_id, _heading, order))
                order += 1

        for p in paras:
            if buf and size + len(p) > max_chars:
                emit(buf)
                buf, size = [], 0
            buf.append(p)
            size += len(p) + 1
        if buf:
            emit(buf)
    return passages
