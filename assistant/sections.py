"""Parse the HR employee handbook Markdown into structured section dictionaries."""
from __future__ import annotations

import re

CHAPTER_RE = re.compile(r"^##\s+(.+)$")
SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+)$")
ABBR_RE = re.compile(r"^-\s+([A-Za-z0-9&]+)\s*:\s*([^.(]+)")


def parse_sections(text: str) -> list[dict]:
    """Split handbook Markdown into sections: {id, title, chapter, body, is_appendix}."""
    sections: list[dict] = []
    chapter = ""
    current: dict | None = None
    body_lines: list[str] = []

    def flush() -> None:
        if current is not None:
            current["body"] = "\n".join(body_lines).strip()
            sections.append(current)

    for line in text.splitlines():
        chap_match = CHAPTER_RE.match(line)
        if chap_match:
            flush()
            current = None
            body_lines = []
            chapter = chap_match.group(1).strip()
            continue

        sec_match = SECTION_RE.match(line)
        if sec_match:
            flush()
            sec_id = sec_match.group(1).strip()
            title = sec_match.group(2).strip()
            is_appendix = chapter.lower().startswith("appendix") or bool(re.match(r"^[A-Z]\.", sec_id))
            current = {
                "id": sec_id,
                "title": title,
                "chapter": chapter,
                "body": "",
                "is_appendix": is_appendix,
            }
            body_lines = []
            continue

        if current is not None:
            body_lines.append(line)

    flush()
    return sections


def format_section(section: dict) -> str:
    """Return the handbook section heading string, e.g. '4.2 Earned leave'."""
    return f"{section['id']} {section['title']}"


def parse_abbreviations(sections: list[dict]) -> dict[str, str]:
    """Extract lowercase abbreviation -> expansion pairs from Appendix B."""
    mapping: dict[str, str] = {}
    for sec in sections:
        if sec["is_appendix"] and sec["id"].startswith("B."):
            for line in sec["body"].splitlines():
                match = ABBR_RE.match(line.strip())
                if match:
                    short = match.group(1).strip().lower()
                    expansion = match.group(2).split(",")[0].strip().lower()
                    mapping[short] = expansion
    return mapping
