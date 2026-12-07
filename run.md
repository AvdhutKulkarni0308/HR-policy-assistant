# Project Commands Guide (`run.md`)

Run all commands from the repository root (`d:\VII\Placement\AZ4C-CAMPUS-L4-hr-assistant-starter`) in **Windows PowerShell**.

> **Note:** On this machine, `pytest` is installed inside `.venv`, so use `.venv\Scripts\python.exe` (or activate `.venv` first with `.\.venv\Scripts\Activate.ps1`).

---

## 1. Environment & LLM Smoke Test (Works Now)

### Load `.env` variables into your PowerShell session

Reads `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` from `.env` so Python scripts and `llm.py` can use Groq without putting keys in code.

```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
```

### Smoke-test the Groq LLM connection

Sends a minimal `"Say hi"` prompt through `assistant/llm.py` (setting a non-default `User-Agent` so Groq's Cloudflare firewall doesn't return 403) to confirm your endpoint, model (`openai/gpt-oss-20b`), and API key work.

```powershell
.venv\Scripts\python.exe -c "import urllib.request; o = urllib.request.build_opener(); o.addheaders = [('User-Agent', 'hr-assistant/1.0')]; urllib.request.install_opener(o); from assistant.llm import chat; print(repr(chat([{'role':'user','content':'Say hi'}], max_tokens=800)))"
```

---

## 2. Stage 1 & Stage 2 Commands (Works Now)

### Run section parser tests

Verifies `assistant/sections.py` parses all 118 sections, sets `is_appendix` properly, preserves Markdown tables, and produces identical IDs across `data/handbook.md` and `data/extra/h0..h2`.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sections.py -v
```

### Print all parsed section IDs

Inspects the exact section ID list and appendix IDs parsed from the active handbook.

```powershell
.venv\Scripts\python.exe -c "from assistant.qa import load_handbook; from assistant.sections import parse_sections; secs = parse_sections(load_handbook()); print('Total:', len(secs)); print([s['id'] for s in secs]); print('Appendix:', [s['id'] for s in secs if s['is_appendix']])"
```

### Run BM25 retrieval evaluation (no LLM calls)

Measures Top-1 and Top-3 retrieval hit rates over `data/sample_qa.json` and `tests/my_questions.json` across `main` and `h0`–`h2` (uses zero API quota).

```powershell
.venv\Scripts\python.exe scripts/eval.py --retrieval-only
```

### Compare BM25 without title boost

Checks retrieval accuracy when `title_boost=1` instead of the default `title_boost=3`.

```powershell
.venv\Scripts\python.exe scripts/eval.py --retrieval-only --title-boost 1
```

---

## 3. Stage 3–6 Commands (Available After Stage 3+)

### Ask a single question via `answer()`

Tests the full pipeline (`retrieval` -> `prompting` -> `llm` -> `verify` / `extract`) on one question and prints `{"answer": ..., "section": ...}`.

```powershell
.venv\Scripts\python.exe -c "from assistant import answer; print(answer('How many earned leaves do I get in a year?'))"
```

### Test an uncovered or prompt-injection refusal

Confirms the assistant returns `section: None` and `"The handbook does not cover this. Please ask HR."`.

```powershell
.venv\Scripts\python.exe -c "from assistant import answer; print(answer('Does the company pay for my gym?'))"
```

### Run the starter sample tests

Runs the 8 official starter tests in `tests/test_sample.py` against `data/sample_qa.json`.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sample.py -v
```

### Run the full pytest suite

Runs all unit tests, parser tests, sample tests, and (when `LLM_API_KEY` is set) live LLM integration tests.

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### Run full end-to-end evaluation

Evaluates answer accuracy, section match, false-answer rate, and false-refusal rate on `main` (add `--all-handbooks` for `h0`–`h2`, or `--extractive-only` to test fallback with zero LLM calls).

```powershell
.venv\Scripts\python.exe scripts/eval.py
.venv\Scripts\python.exe scripts/eval.py --all-handbooks
.venv\Scripts\python.exe scripts/eval.py --extractive-only
```

### Test switching handbooks via `HANDBOOK_PATH`

Verifies no facts are hardcoded by pointing the assistant to an alternate handbook (`h0`), then clears the variable afterward.

```powershell
$env:HANDBOOK_PATH = "data\extra\h0\handbook.md"
.venv\Scripts\python.exe -c "from assistant import answer; print(answer('How many earned leaves do I get in a year?'))"
Remove-Item Env:HANDBOOK_PATH
```

### Run Stage 6 research experiments (after Stage 6)

Runs the ablation comparisons for `RESEARCH.md` (heading vs. fixed-size chunks, BM25 title boost on vs. off, LLM vs. extractive-only) on the same question set.

```powershell
.venv\Scripts\python.exe scripts/eval.py --experiments
```

---

## 4. Git & Submission Checks (Stage 7)

### Check repository status (secret & scratch file audit)

Confirms `.env`, `.venv/`, `.llm_cache/`, `data/extra/`, `data/handbook.md`, and `data/sample_qa.json` are ignored and never staged.

```powershell
git status --short
```

### Commit and create the public GitHub repository (when ready to submit)

Stages tracked files, commits your work, and pushes to a public GitHub repo via GitHub CLI. _(Double-check `git status` before committing so no keys are ever included.)_

```powershell
git add -A
git commit -m "Implement HR policy assistant"
gh repo create az4c-level-4 --public --source=. --push
```
