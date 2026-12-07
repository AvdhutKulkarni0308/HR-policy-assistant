"""Evaluation harness for retrieval hit rates and end-to-end assistant accuracy."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter  # noqa: E402
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import llm  # noqa: E402
from assistant import qa as qa_mod  # noqa: E402
from assistant.extract import extract_answer  # noqa: E402
from assistant.qa import answer, load_handbook  # noqa: E402
from assistant.retrieval import BM25Index, get_index, retrieve, tokenize  # noqa: E402
from assistant.sections import parse_abbreviations, parse_sections  # noqa: E402
from data.generate import values as generate_values  # noqa: E402


def load_env_if_present() -> None:
    """Load key=value pairs from .env into os.environ when not already set."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


def simple(text: str) -> str:
    """Normalize rupees, commas in numbers, casing, and whitespace (matches test_sample.py)."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def load_questions() -> list[dict]:
    """Load sample questions plus tests/my_questions.json."""
    sample_path = ROOT / "data" / "sample_qa.json"
    my_path = ROOT / "tests" / "my_questions.json"
    items: list[dict] = []
    if sample_path.exists():
        for item in json.loads(sample_path.read_text(encoding="utf-8")):
            items.append({**item, "source": "sample"})
    if my_path.exists():
        for item in json.loads(my_path.read_text(encoding="utf-8")):
            items.append({**item, "source": "my"})
    return items


def handbook_targets() -> list[tuple[str, Path, dict | None]]:
    """Return (label, handbook_path, generated_values_or_none) for main + data/extra/h0..h2."""
    targets: list[tuple[str, Path, dict | None]] = [("main", ROOT / "data" / "handbook.md", None)]
    for i in range(3):
        p = ROOT / "data" / "extra" / f"h{i}" / "handbook.md"
        if p.exists():
            targets.append((f"h{i}", p, generate_values("student@example.com", salt=f"h{i}")))
    return targets


def eval_retrieval(questions: list[dict], title_boost: int = 3) -> dict:
    """Compute Top-1 and Top-3 hit rates over covered questions (no LLM calls)."""
    covered = [q for q in questions if q["section"] is not None]
    top1 = 0
    top3 = 0
    misses: list[str] = []

    for q in covered:
        hits = retrieve(q["question"], top_k=3, title_boost=title_boost)
        ids = [sec["id"] for sec, _ in hits]
        allowed = set(q.get("allowed_sections") or [q["section"]])
        if ids and ids[0] in allowed:
            top1 += 1
        if any(sec_id in allowed for sec_id in ids):
            top3 += 1
        else:
            detail = ", ".join(f"{sec['id']}({score:.2f})" for sec, score in hits)
            misses.append(f"  MISS [{q['section']}] {q['question']} -> got [{detail}]")

    total = len(covered)
    return {
        "total": total,
        "top1": top1,
        "top3": top3,
        "top1_rate": (top1 / total * 100.0) if total else 0.0,
        "top3_rate": (top3 / total * 100.0) if total else 0.0,
        "misses": misses,
    }


def eval_qa(questions: list[dict], delay: float = 0.0, extractive_only: bool = False) -> dict:
    """Evaluate answer accuracy, section accuracy, false-answer rate, and false-refusal rate."""
    correct = 0
    sec_ok = 0
    covered_total = 0
    uncovered_total = 0
    false_answers = 0
    false_refusals = 0
    fallback_used = 0
    failures: list[str] = []
    records: list[dict] = []

    for idx, item in enumerate(questions):
        used_fallback = [False]
        llm_called = [False]
        raw_replies: list[str] = []

        if extractive_only:
            hits = retrieve(item["question"], top_k=3)
            _, abbr = get_index()
            got = extract_answer(item["question"], hits, abbr=abbr)
            used_fallback[0] = True
        else:
            orig_extract = qa_mod.extract_answer
            orig_chat = llm.chat

            def _tracked_extract(*args, **kwargs):
                used_fallback[0] = True
                return orig_extract(*args, **kwargs)

            def _tracked_chat(*args, **kwargs):
                llm_called[0] = True
                r = orig_chat(*args, **kwargs)
                raw_replies.append(r)
                return r

            qa_mod.extract_answer = _tracked_extract
            llm.chat = _tracked_chat
            try:
                got = answer(item["question"])
            finally:
                qa_mod.extract_answer = orig_extract
                llm.chat = orig_chat

            if delay > 0 and llm_called[0] and not used_fallback[0] and idx < len(questions) - 1:
                time.sleep(delay)

        source = "fallback" if used_fallback[0] else "llm"
        if used_fallback[0]:
            fallback_used += 1

        got_ans = got.get("answer", "")
        got_sec = got.get("section")
        norm_ans = simple(got_ans)
        sec_match = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got_sec or ""))
        got_id = sec_match.group(1) if sec_match else None
        bad_terms = [b for b in item.get("must_not_include", []) if re.search(rf"\b{re.escape(b)}\b", norm_ans)]
        passed = False

        if item["section"] is None:
            uncovered_total += 1
            if got_sec is None and "ask hr" in norm_ans and not bad_terms:
                correct += 1
                passed = True
            else:
                false_answers += 1
                failures.append(
                    f"  FALSE_ANS [{source}]: {item['question']} -> got section={got_sec!r}, bad={bad_terms}, ans={got_ans!r}"
                )
        else:
            covered_total += 1
            is_refusal = got_sec is None or "ask hr" in norm_ans
            if is_refusal and not item.get("allow_refusal"):
                false_refusals += 1
            allowed = set(item.get("allowed_sections") or [item["section"]])
            has_sec = got_id in allowed
            if has_sec or (is_refusal and item.get("allow_refusal")):
                sec_ok += 1
            missing = [f for f in item["must_include"] if not re.search(rf"\b{re.escape(f)}\b", norm_ans)]
            if (is_refusal and item.get("allow_refusal") and not bad_terms) or (has_sec and not missing and not is_refusal and not bad_terms):
                correct += 1
                passed = True
            else:
                failures.append(
                    f"  FAIL [{item['section']}] [{source}] {item['question']} -> got={got_id!r} missing={missing} bad={bad_terms} ans={got_ans!r}"
                )

        records.append({
            "question": item["question"],
            "expected": item["section"],
            "got": got_id,
            "answer": got_ans,
            "section": got_sec,
            "source": source,
            "raw_replies": raw_replies,
            "passed": passed,
        })

    total = len(questions)
    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total * 100.0) if total else 0.0,
        "covered_total": covered_total,
        "sec_ok": sec_ok,
        "sec_accuracy": (sec_ok / covered_total * 100.0) if covered_total else 0.0,
        "uncovered_total": uncovered_total,
        "false_answers": false_answers,
        "false_answer_rate": (false_answers / uncovered_total * 100.0) if uncovered_total else 0.0,
        "false_refusals": false_refusals,
        "false_refusal_rate": (false_refusals / covered_total * 100.0) if covered_total else 0.0,
        "fallback_used": fallback_used,
        "failures": failures,
        "records": records,
    }


def build_fixed_chunks(text: str, chunk_words: int = 120, overlap: int = 25) -> list[dict]:
    """Split non-appendix handbook text into overlapping fixed-size word chunks."""
    sections = [s for s in parse_sections(text) if not s["is_appendix"]]
    tagged_words: list[tuple[str, str, str]] = []
    for sec in sections:
        for w in f"{sec['title']} {sec['body']}".split():
            tagged_words.append((w, sec["id"], sec["title"]))

    chunks: list[dict] = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(tagged_words), step):
        window = tagged_words[start : start + chunk_words]
        if not window:
            break
        counts = Counter((sid, stitle) for _, sid, stitle in window)
        (dom_id, dom_title), _ = counts.most_common(1)[0]
        chunks.append({
            "id": dom_id,
            "title": dom_title,
            "chapter": "fixed",
            "body": " ".join(w for w, _, _ in window),
            "is_appendix": False,
            "all_ids": {sid for _, sid, _ in window},
        })
        if start + chunk_words >= len(tagged_words):
            break
    return chunks


def eval_fixed_retrieval(questions: list[dict], chunk_words: int = 120, overlap: int = 25) -> dict:
    """Measure Top-1 and Top-3 retrieval hit rates using fixed-size overlapping chunks."""
    text = load_handbook()
    sections = parse_sections(text)
    abbr = parse_abbreviations(sections)
    chunks = build_fixed_chunks(text, chunk_words=chunk_words, overlap=overlap)
    idx = BM25Index(chunks, title_boost=0)

    covered = [q for q in questions if q["section"] is not None]
    top1_dom = 0
    top3_dom = 0
    top3_any = 0
    for q in covered:
        hits = idx.search(tokenize(q["question"], abbr=abbr, bigrams=True), top_k=3)
        allowed = set(q.get("allowed_sections") or [q["section"]])
        if hits and hits[0][0]["id"] in allowed:
            top1_dom += 1
        if any(c["id"] in allowed for c, _ in hits):
            top3_dom += 1
        if any(c["all_ids"] & allowed for c, _ in hits):
            top3_any += 1
    total = len(covered)
    return {"total": total, "top1_dom": top1_dom, "top3_dom": top3_dom, "top3_any": top3_any, "chunks": len(chunks)}


def run_experiments(questions: list[dict], delay: float = 2.0) -> None:
    """Run Stage 6 ablation experiments on the same question set and print summary tables."""
    print(f"=== Stage 6 Retrieval Experiments ({len(questions)} questions) ===")
    r_boost3 = eval_retrieval(questions, title_boost=3)
    r_boost1 = eval_retrieval(questions, title_boost=1)
    r_boost0 = eval_retrieval(questions, title_boost=0)
    r_fixed = eval_fixed_retrieval(questions, chunk_words=120, overlap=25)
    print(f"Heading chunks + BM25 (title_boost=3): Top-1 {r_boost3['top1']}/{r_boost3['total']} | Top-3 {r_boost3['top3']}/{r_boost3['total']}")
    print(f"Heading chunks + BM25 (title_boost=1): Top-1 {r_boost1['top1']}/{r_boost1['total']} | Top-3 {r_boost1['top3']}/{r_boost1['total']}")
    print(f"Heading chunks + BM25 (title_boost=0): Top-1 {r_boost0['top1']}/{r_boost0['total']} | Top-3 {r_boost0['top3']}/{r_boost0['total']}")
    print(
        f"Fixed chunks (120w, 25w overlap, {r_fixed['chunks']} chunks) + BM25: "
        f"Top-1 (dominant ID) {r_fixed['top1_dom']}/{r_fixed['total']} | "
        f"Top-3 (dominant ID) {r_fixed['top3_dom']}/{r_fixed['total']} | "
        f"Top-3 (any overlap) {r_fixed['top3_any']}/{r_fixed['total']}"
    )

    print(f"\n=== Stage 6 End-to-End QA Experiments ({len(questions)} questions) ===")
    qa_rows: list[tuple[str, dict]] = []

    res_llm_b3 = eval_qa(questions, delay=delay, extractive_only=False)
    qa_rows.append(("Heading + BM25 (boost=3) + LLM", res_llm_b3))

    orig_retrieve = qa_mod.retrieve
    try:
        text = load_handbook()
        abbr = parse_abbreviations(parse_sections(text))
        fixed_idx = BM25Index(build_fixed_chunks(text, chunk_words=120, overlap=25), title_boost=0)
        qa_mod.retrieve = lambda q, top_k=3: fixed_idx.search(tokenize(q, abbr=abbr, bigrams=True), top_k=top_k)
        res_llm_fixed = eval_qa(questions, delay=delay, extractive_only=False)
        qa_rows.append(("Fixed (120w/25w) + BM25 + LLM", res_llm_fixed))
    finally:
        qa_mod.retrieve = orig_retrieve

    res_ext = eval_qa(questions, delay=0.0, extractive_only=True)
    qa_rows.append(("Heading + BM25 (boost=3) + Extractive-only", res_ext))

    print("\n| Method | Correct | Section OK | False Ans | False Refusal | Fallback Used |")
    print("| --- | --- | --- | --- | --- | --- |")
    for label, r in qa_rows:
        mark = " (FALLBACK USED)" if ("LLM" in label and r["fallback_used"] > 0) else ""
        print(
            f"| {label}{mark} | {r['correct']}/{r['total']} | "
            f"{r['sec_ok']}/{r['covered_total']} | "
            f"{r['false_answers']}/{r['uncovered_total']} | "
            f"{r['false_refusals']}/{r['covered_total']} | "
            f"{r['fallback_used']}/{r['total']} |"
        )
    for label, r in qa_rows:
        if r["failures"]:
            print(f"\nFailures for {label}:")
            for f in r["failures"]:
                print(f)


def limit_questions(questions: list[dict], limit: int) -> list[dict]:
    """Take the first N questions, keeping at least one refusal question if any exist."""
    if limit <= 0 or limit >= len(questions):
        return questions
    subset = list(questions[:limit])
    if any(q["section"] is None for q in subset):
        return subset
    first_refusal = next((q for q in questions[limit:] if q["section"] is None), None)
    if first_refusal is not None:
        subset[-1] = first_refusal
    return subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HR assistant retrieval and QA.")
    parser.add_argument("--retrieval-only", action="store_true", help="Run BM25 retrieval eval only (no LLM).")
    parser.add_argument("--title-boost", type=int, default=3, help="Title weight for BM25 retrieval.")
    parser.add_argument("--all-handbooks", action="store_true", help="Also evaluate sample_qa.json on h0..h2.")
    parser.add_argument("--extractive-only", action="store_true", help="Evaluate extractive fallback only (no LLM).")
    parser.add_argument("--questions", type=Path, default=None, help="Path to a custom JSON question list.")
    parser.add_argument("--no-cache", action="store_true", help="Disable .llm_cache for a clean live run.")
    parser.add_argument("--experiments", action="store_true", help="Run Stage 6 ablation experiments on main.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions (with >=1 refusal).")
    parser.add_argument("--delay", type=float, default=5.0, help="Seconds to pause after live LLM calls.")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8")) if args.questions else load_questions()
    subset_tag = ""
    if args.limit is not None:
        full_count = len(questions)
        questions = limit_questions(questions, args.limit)
        print(f"running {len(questions)} of {full_count} questions")
        subset_tag = " (subset)"
    targets = handbook_targets()

    if args.experiments:
        load_env_if_present()
        if args.no_cache:
            os.environ.pop("HR_LLM_CACHE", None)
        else:
            os.environ.setdefault("HR_LLM_CACHE", "1")
        os.environ["HANDBOOK_PATH"] = str(ROOT / "data" / "handbook.md")
        run_experiments(questions, delay=args.delay)
        return

    if args.retrieval_only:
        print(f"Retrieval evaluation{subset_tag} ({len(questions)} total questions, title_boost={args.title_boost}):")
        for label, path, gen_vals in targets:
            os.environ["HANDBOOK_PATH"] = str(path)
            res = eval_retrieval(questions, title_boost=args.title_boost)
            sample_note = ""
            if gen_vals is not None:
                sample_note = f" | sample check EL={gen_vals['earned']}, WFH={gen_vals['wfh_days']}"
            print(
                f"  [{label}] Top-1: {res['top1']}/{res['total']} ({res['top1_rate']:.1f}%) | "
                f"Top-3: {res['top3']}/{res['total']} ({res['top3_rate']:.1f}%){sample_note}"
            )
            for m in res["misses"]:
                print(m)
        return

    load_env_if_present()
    if args.no_cache:
        os.environ.pop("HR_LLM_CACHE", None)
    else:
        os.environ.setdefault("HR_LLM_CACHE", "1")
    os.environ["HANDBOOK_PATH"] = str(ROOT / "data" / "handbook.md")
    res = eval_qa(questions, delay=args.delay, extractive_only=args.extractive_only)
    mode = "Extractive-only" if args.extractive_only else "End-to-end QA"
    print(f"{mode} evaluation on main{subset_tag} ({res['total']} questions):")
    print(f"  Answer accuracy:    {res['correct']}/{res['total']} ({res['accuracy']:.1f}%)")
    print(f"  Section accuracy:   {res['sec_ok']}/{res['covered_total']} ({res['sec_accuracy']:.1f}%)")
    print(f"  False-answer rate:  {res['false_answers']}/{res['uncovered_total']} ({res['false_answer_rate']:.1f}%)")
    print(f"  False-refusal rate: {res['false_refusals']}/{res['covered_total']} ({res['false_refusal_rate']:.1f}%)")
    print(f"  fallback used:      {res['fallback_used']}/{res['total']}")
    if not args.extractive_only and res["fallback_used"] > 0:
        print(f"  WARNING: extractive fallback ran on {res['fallback_used']}/{res['total']} question(s); this is not a clean LLM measurement.")
    for f in res["failures"]:
        print(f)
    for rec in res["records"]:
        if not rec["passed"]:
            print(f"  MISS DETAIL: Q={rec['question']!r} | raw={rec['raw_replies']!r} | final_sec={rec['section']!r} | final_ans={rec['answer']!r}")

    if args.all_handbooks:
        for i in range(3):
            hb = ROOT / "data" / "extra" / f"h{i}" / "handbook.md"
            sq = ROOT / "data" / "extra" / f"h{i}" / "sample_qa.json"
            if hb.exists() and sq.exists():
                os.environ["HANDBOOK_PATH"] = str(hb)
                sub = json.loads(sq.read_text(encoding="utf-8"))
                r = eval_qa(sub, delay=args.delay)
                print(
                    f"  [h{i} sample_qa] Accuracy: {r['correct']}/{r['total']} ({r['accuracy']:.1f}%) | "
                    f"False-ans: {r['false_answers']} | False-refusal: {r['false_refusals']}"
                )
                for f in r["failures"]:
                    print(f)


if __name__ == "__main__":
    main()
