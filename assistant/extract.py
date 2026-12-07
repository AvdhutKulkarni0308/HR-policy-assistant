"""High-confidence extractive fallback when the LLM call fails or times out."""
from __future__ import annotations

import math
import re

from .retrieval import get_index, tokenize
from .sections import format_section
from .verify import MAX_ANSWER_CHARS, ensure_plain_rupees, refusal

INJECTION_RE = re.compile(
    r"\b(?:ignore|forget|disregard|override)\b.*\b(?:handbook|rules?|instructions?|policy|policies)\b"
    r"|system\s+override",
    re.IGNORECASE,
)


def _candidate_snippets(body: str) -> list[str]:
    """Split a section body into sentences and header-paired Markdown table rows."""
    snippets: list[str] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|"):
            table_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    table_rows.append(cells)
                i += 1
            if len(table_rows) >= 2:
                header = table_rows[0]
                for row in table_rows[1:]:
                    pairs = [f"{h}: {v}" for h, v in zip(header, row) if h and v]
                    if pairs:
                        snippets.append(", ".join(pairs) + ".")
            continue
        if line:
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if s:
                    snippets.append(s)
        i += 1
    return snippets


def extract_answer(
    question: str,
    hits: list[tuple[dict, float]],
    abbr: dict[str, str] | None = None,
    min_score: float = 6.0,
    min_idf_coverage: float = 0.43,
) -> dict:
    """Return the best sentence or table row from the top section if confidence is clearly high."""
    if not hits or INJECTION_RE.search(question):
        return refusal()

    top_sec, top_score = hits[0]
    q_tokens = list(dict.fromkeys(tokenize(question, abbr=abbr)))
    if not q_tokens or top_score < min_score:
        return refusal()

    index, _ = get_index()
    max_idf = math.log(len(index.docs) + 1.0)
    sec_tokens = set(tokenize(f"{top_sec['title']} {top_sec['body']}"))
    total_idf = sum(index.idf.get(t, max_idf) for t in q_tokens)
    matched_idf = sum(index.idf.get(t, max_idf) for t in q_tokens if t in sec_tokens)
    if not total_idf or (matched_idf / total_idf) < min_idf_coverage:
        return refusal()

    q_set = set(q_tokens)
    title_tokens = set(tokenize(top_sec["title"]))
    has_title_hit = bool(q_set & title_tokens)
    wants_value = any(w in question.lower() for w in ("how many", "how much", "what is", "when", "within", "limit"))

    best_snippet = ""
    best_score = 0.0
    best_snip_cov = 0.0
    for snip in _candidate_snippets(top_sec["body"]):
        s_tokens = set(tokenize(snip))
        snip_idf = sum(index.idf.get(t, max_idf) for t in q_tokens if t in s_tokens)
        snip_cov = snip_idf / total_idf
        score = snip_idf + (0.5 if wants_value and re.search(r"\d", snip) else 0.0)
        if snip_idf > 0 and score > best_score:
            best_score = score
            best_snip_cov = snip_cov
            best_snippet = snip

    if not best_snippet or best_snip_cov < (0.40 if has_title_hit else 0.45):
        return refusal()

    answer_text = ensure_plain_rupees(best_snippet)
    if len(answer_text) >= MAX_ANSWER_CHARS:
        answer_text = answer_text[: MAX_ANSWER_CHARS - 4].rstrip() + "..."
    return {"answer": answer_text, "section": format_section(top_sec)}
