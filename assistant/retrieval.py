"""BM25 keyword retrieval over non-appendix handbook sections."""
from __future__ import annotations

import math
import re
from collections import Counter

from .sections import parse_abbreviations, parse_sections

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "how", "i", "if", "in", "is", "it", "many", "may",
    "me", "much", "my", "of", "on", "or", "per", "so", "that", "the",
    "their", "them", "there", "this", "to", "up", "was", "we", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
}

_INDEX_CACHE: dict[tuple[str, int], tuple["BM25Index", dict[str, str]]] = {}


def _stem(word: str) -> str:
    """Lightweight plural stripping so 'leaves' matches 'leave' and 'holidays' matches 'holiday'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str, abbr: dict[str, str] | None = None, bigrams: bool = False) -> list[str]:
    """Lowercase, strip currency/punctuation, expand Appendix B abbreviations, drop stopwords."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("₹", " "))
    raw_tokens = [tok.strip("&") for tok in re.findall(r"[a-z0-9&]+", cleaned)]
    base: list[str] = []
    expanded: list[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        if abbr and tok in abbr:
            expanded.extend(tokenize(abbr[tok], bigrams=bigrams))
        if tok not in STOPWORDS:
            base.append(_stem(tok))
    tokens = list(base) + expanded
    if bigrams and len(base) > 1:
        tokens.extend(f"{a}_{b}" for a, b in zip(base, base[1:]))
    return tokens


class BM25Index:
    """Simple Okapi BM25 scorer over parsed policy sections."""

    def __init__(self, docs: list[dict], title_boost: int = 3, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        df: Counter[str] = Counter()

        for doc in docs:
            doc_tokens = tokenize(doc["title"], bigrams=True) * title_boost + tokenize(doc["body"], bigrams=True)
            tf = Counter(doc_tokens)
            self.doc_tf.append(tf)
            self.doc_len.append(len(doc_tokens))
            df.update(tf.keys())

        n = len(docs) or 1
        self.avgdl = sum(self.doc_len) / n
        self.idf = {t: math.log((n - count + 0.5) / (count + 0.5) + 1.0) for t, count in df.items()}

    def search(self, query_tokens: list[str], top_k: int = 3) -> list[tuple[dict, float]]:
        """Return top_k (section, score) pairs sorted by descending BM25 score."""
        unique_terms = list(dict.fromkeys(query_tokens))
        scored: list[tuple[dict, float]] = []
        for doc, tf, dl in zip(self.docs, self.doc_tf, self.doc_len):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / (self.avgdl or 1.0)))
            for term in unique_terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / (freq + norm)
            scored.append((doc, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def get_index(title_boost: int = 3) -> tuple[BM25Index, dict[str, str]]:
    """Build or reuse the BM25 index keyed on the active handbook path."""
    from .qa import handbook_path, load_handbook

    key = (str(handbook_path()), title_boost)
    if key not in _INDEX_CACHE:
        sections = parse_sections(load_handbook())
        policy_sections = [s for s in sections if not s["is_appendix"]]
        abbr = parse_abbreviations(sections)
        _INDEX_CACHE[key] = (BM25Index(policy_sections, title_boost=title_boost), abbr)
    return _INDEX_CACHE[key]


def retrieve(question: str, top_k: int = 3, title_boost: int = 3) -> list[tuple[dict, float]]:
    """Return the top_k non-appendix (section, score) matches for a question."""
    index, abbr = get_index(title_boost=title_boost)
    q_tokens = tokenize(question, abbr=abbr, bigrams=True)
    if not q_tokens:
        return []
    return index.search(q_tokens, top_k=top_k)
