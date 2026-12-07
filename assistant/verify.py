"""Strict grounding verification for assistant answers."""
from __future__ import annotations

import re

from .sections import format_section

REFUSAL_TEXT = "The handbook does not cover this. Please ask HR."
MAX_ANSWER_CHARS = 800

RUPEE_RE = re.compile(r"₹\s*(\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}


def refusal() -> dict:
    """Standard refusal response."""
    return {"answer": REFUSAL_TEXT, "section": None}


def strip_rupees_commas(text: str) -> str:
    """Remove rupee symbol and commas inside numbers so ₹3,00,000 becomes 300000."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.replace("₹", ""))


def ensure_plain_rupees(text: str) -> str:
    """Append plain digits after formatted rupee amounts if not already present nearby."""
    def _add_plain(match: re.Match) -> str:
        raw = match.group(0)
        digits = match.group(1).replace(",", "")
        if f"({digits}" in text:
            return raw
        return f"{raw} ({digits} rupees)"

    updated = RUPEE_RE.sub(_add_plain, text)
    return updated if len(updated) < MAX_ANSWER_CHARS else text


def section_numbers(section_text: str) -> set[str]:
    """Collect all numeric values (and small spelled-out number words) present in a section."""
    cleaned = strip_rupees_commas(section_text)
    nums = set(NUMBER_RE.findall(cleaned))
    for word in re.findall(r"[a-z]+", cleaned.lower()):
        if word in WORD_NUMBERS:
            nums.add(WORD_NUMBERS[word])
    return nums


def verify_answer(sec_id: str | None, answer_text: str, supplied_sections: list[dict]) -> dict:
    """Verify section membership, number grounding, and length (< 800 chars); otherwise refuse."""
    if not sec_id or not answer_text:
        return refusal()

    by_id = {s["id"]: s for s in supplied_sections}
    section = by_id.get(sec_id)
    if section is None:
        return refusal()

    clean_ans = " ".join(answer_text.split())
    lower = clean_ans.lower()
    if any(phrase in lower for phrase in ("not_covered", "does not cover", "ask hr")):
        return refusal()

    clean_ans = ensure_plain_rupees(clean_ans)
    if not clean_ans or len(clean_ans) >= MAX_ANSWER_CHARS:
        return refusal()

    allowed_nums = section_numbers(f"{section['title']}\n{section['body']}")
    ans_nums = NUMBER_RE.findall(strip_rupees_commas(clean_ans))
    if any(num not in allowed_nums for num in ans_nums):
        return refusal()

    return {"answer": clean_ans, "section": format_section(section)}
