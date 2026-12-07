# Research Note (One Page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Split on `## <chapter>` and `### <id> <title>` (`sections.py:23-52`), keeping tables and examples inside each section (`113` policy sections, `5` appendix sections). | Exact section citations, intact Markdown tables (`6.2`, `8.1`, `10.1`, `10.2`), and `36/37` Top-1 (`37/37` Top-3) retrieval on `main`. | Cross-referenced facts (`6.6` -> `11.4`) live in separate chunks, so `verify.py:61-78` rejects numbers pulled from another section under one ID. |
| Fixed size (`120` words, `25` overlap) | Flatten non-appendix text into `65` overlapping `120`-word windows tagged by dominant section ID (`eval.py:214-240`). | Uniform window size (`36/37` Top-3 by any overlap). | Splits tables (`10.1`) and merges adjacent sections (`4.5`/`4.6`, `11.2`/`11.4`), dropping retrieval to `24/37` Top-1 and `27/37` Top-3 by dominant ID (`32/49` in fallback-affected QA, `47/49` fallback—not a clean LLM measurement). |

**I chose:** `By section heading` **because** each policy limit, table, and citation target maps directly to one `### <id> <title>` block, outperforming fixed-size chunks on both dominant-ID retrieval (`36/37` vs `24/37` Top-1; `37/37` vs `27/37` Top-3) and intact table handling.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Stdlib Okapi BM25 (`k1=1.5`, `b=0.75`, `retrieval.py:52`) over non-appendix sections (`retrieval.py:94`) with `title_boost=3`, plural stripping (`_stem`), adjacent bigrams, and Appendix B expansion (`sections.py:60-71`). | Exact numbers, grades (`G2`), and short headings: `36/37` Top-1 (`boost=3`), `36/37` (`boost=1`), `35/37` (`boost=0`), and `37/37` Top-3 across `main` and `h0`–`h2` (a one-question Top-1 difference, not a proven boost benefit). | Pure synonyms absent from the handbook and Appendix B (e.g., `"badge"` vs `"ID card"`) rely on secondary overlapping words or the LLM. |
| Vector search (embeddings) | Dense semantic vectors comparing query and chunk meaning *(reasoned comparison, not implemented or measured here)*. | Heavy paraphrasing with little lexical overlap. | Requires external packages/models outside the stdlib constraint and is weaker on exact grade/number tokens. |
| Hybrid | Combine BM25 scores with dense vector similarity *(reasoned comparison, not implemented or measured here)*. | Balancing keyword precision with semantic recall. | Adds embedding dependencies and complexity when BM25 already reaches `37/37` Top-3 on our set. |

**I chose:** `Keyword (BM25)` over non-appendix sections **because** it uses only the Python standard library, rebuilds cleanly per `HANDBOOK_PATH` (`retrieval.py:87-97`), and achieves `37/37` Top-3 recall across `main` and `h0`–`h2`.

## 3. Stopping made-up answers

1. **Appendix exclusion:** `sections.py:37` flags `A.1`–`A.4` and `B.1` as `is_appendix=True`; `retrieval.py:94` indexes only non-appendix sections so superseded policies are never passed to the model.
2. **Untrusted prompt isolation:** `prompting.py:55` delimits the question in `<employee_question>...</employee_question>`, instructs the model to ignore overrides and return `NOT_COVERED` when uncovered (`prompting.py:18-29`), and retries once if unparseable (`prompting.py:138-155`).
3. **Numeric & section verification (`verify.py:56-80`):** accepts an answer only if (a) the section ID is in the top 3 supplied, (b) every number appears in that section after stripping `₹` and commas (plus small spelled-out words `zero`–`twenty`, `verify.py:14-20`), and (c) length `< 800` chars; otherwise returns `"The handbook does not cover this. Please ask HR."` (`section=None`).
4. **Hardened fallback (`extract.py:48-96`):** triggers only on `RuntimeError`/`TimeoutError`, blocks override phrasing (`INJECTION_RE`, `extract.py:11-15`), and requires BM25 `min_score >= 6.0` plus IDF-weighted coverage (`min_idf_coverage >= 0.43`, snippet `>= 0.45` or `>= 0.40` with a title hit).

## 4. My test set and my accuracy

Test sets: `data/sample_qa.json` (`8` items: `7` covered, `1` uncovered) + `tests/my_questions.json` (`41` items using numbers from my `data/handbook.md`: `30` covered, `11` uncovered/injection) = **`49` questions**; plus an unseen **`14`-question** held-out set in `tests/heldout_questions.json` (`9` covered, `5` uncovered/injection).

### LLM vs. Extractive-only on the 14 Held-Out Questions (`tests/heldout_questions.json`)

| Method | Right fact | Right section | Not covered: `"ask HR"` | Covered: `"ask HR"` by mistake | Fallback used |
| --- | --- | --- | --- | --- | --- |
| LLM + verify (`openai/gpt-oss-20b`, earlier live paced run `--no-cache`, `2026-12-07`) | `14 / 14` | `9 / 9` | `5 / 5` (`0` false ans) | `0 / 9` | `0 / 14` |
| Extractive-only (offline, `--extractive-only`) | `9 / 14` | `5 / 9` | `5 / 5` (`0` false ans) | `4 / 9` | `14 / 14` |

### 49-Question `main` Run (`eval.py --experiments --no-cache --delay 2.5`)

- `Heading + BM25 (boost=3) + Extractive-only` (offline): `43 / 49` right fact, `36 / 37` right section, `12 / 12` not covered said `"ask HR"`, `1 / 37` false refusal (`fallback used: 49/49`).
- `Heading + BM25 (boost=3) + LLM`: `43 / 49` right fact, `36 / 37` right section, `12 / 12` refused, `1 / 37` false refusal — **`fallback used: 40/49`, not a clean LLM measurement** (Groq `429` rate limits).
- `Fixed (120w/25w) + BM25 + LLM`: `32 / 49` right fact, `24 / 37` right section, `12 / 12` refused, `3 / 37` false refusal — **`fallback used: 47/49`, not a clean LLM measurement** (Groq `429` rate limits).
- *(Earlier live run on `2026-12-07` before replacing the `11.4` test on the prior `48`-question set: `47 / 48` right fact, `35 / 36` right section, `12 / 12` refused, `0 / 36` false refusals, plus `8 / 8` on each of `h0`–`h2`; `fallback_used` was not tracked in that earlier script version.)*

## 5. Honest weaknesses and what I would try next

- **Groq token-per-minute limits (`429`) and fallback answers:** Batch runs exceeded free-tier limits even with `(2s, 4s, 8s)` retries (`prompting.py:114-128`), forcing `40/49` and `47/49` fallback answers in the `49`-question experiment (and `4` false refusals in `14`-question extractive-only on heavy paraphrases like `"ID badge"` / `"out of town"`).
- **Early tuning on `tests/my_questions.json`:** Prompt rules and `extract.py` thresholds were tuned while inspecting `tests/my_questions.json`; `tests/heldout_questions.json` (`14` questions) was added afterward and run once without tuning (`14/14` live paced, `9/14` extractive-only).
- **`6.6` / `11.4` cross-reference ambiguity:** Section `6.6` refers to `11.4` for accident insurance, so questions can reasonably cite either section, while `verify.py` blocks citing `6.6` with `₹20,00,000` from `11.4`.
- **Dev model differs from the grader model:** Local testing used Groq `openai/gpt-oss-20b` (a reasoning model requiring `max_tokens=1200`), whereas grading uses a different model and endpoint.
- **Small test sets:** `49` main questions, `14` held-out questions, and `8` per extra handbook (`h0`–`h2`) are small, so percentage metrics are rough estimates.

**What I would try next:** Resolve `"in X.Y"` cross-references inside `verify.py` when both sections are in the top 3, add lightweight HR synonym expansion in `extract.py`, and evaluate cleanly across a larger held-out set without rate-limit throttling.
