"""Tests for assistant.sections across the main handbook and data/extra/h0..h2."""
from pathlib import Path

import pytest

from assistant.qa import load_handbook
from assistant.sections import format_section, parse_abbreviations, parse_sections

ROOT = Path(__file__).resolve().parents[1]
EXTRA_PATHS = [ROOT / "data" / "extra" / f"h{i}" / "handbook.md" for i in range(3)]


def test_parse_sections_fields_and_appendices():
    sections = parse_sections(load_handbook())
    assert len(sections) > 80

    required = {"id", "title", "chapter", "body", "is_appendix"}
    for sec in sections:
        assert set(sec) == required
        assert sec["id"] and sec["title"] and sec["chapter"] and sec["body"]
        expected_app = sec["id"].startswith(("A.", "B."))
        assert sec["is_appendix"] is expected_app

    appendix_ids = [s["id"] for s in sections if s["is_appendix"]]
    assert appendix_ids == ["A.1", "A.2", "A.3", "A.4", "B.1"]


def test_tables_and_examples_kept_in_bodies():
    by_id = {s["id"]: s for s in parse_sections(load_handbook())}

    for table_id in ("6.2", "8.1", "10.1", "10.2"):
        body = by_id[table_id]["body"]
        assert "|---|" in body, f"Markdown table missing in {table_id}"

    assert "Example:" in by_id["6.2"]["body"]
    assert "Example:" in by_id["8.1"]["body"]
    assert format_section(by_id["4.2"]) == "4.2 Earned leave"

    abbr = parse_abbreviations(list(by_id.values()))
    assert abbr.get("wfh") == "work from home"
    assert abbr.get("el") == "earned leave"


@pytest.mark.parametrize("extra_path", EXTRA_PATHS, ids=["h0", "h1", "h2"])
def test_extra_handbooks_match_ids_and_tables(monkeypatch, extra_path):
    if not extra_path.exists():
        pytest.skip(f"{extra_path} not generated")

    base_sections = parse_sections(load_handbook())
    base_ids = [s["id"] for s in base_sections]
    base_flags = [s["is_appendix"] for s in base_sections]

    monkeypatch.setenv("HANDBOOK_PATH", str(extra_path))
    extra_sections = parse_sections(load_handbook())

    assert [s["id"] for s in extra_sections] == base_ids
    assert [s["is_appendix"] for s in extra_sections] == base_flags

    by_id = {s["id"]: s for s in extra_sections}
    for table_id in ("6.2", "8.1", "10.1", "10.2"):
        assert "|---|" in by_id[table_id]["body"]
