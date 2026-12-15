"""The Compare Models tab must name the two models it compares (from /api/config), never call the second model an LLM."""
from pathlib import Path

HTML = (Path(__file__).resolve().parents[2] / "static" / "index.html").read_text(encoding="utf-8")


def _diff_builder() -> str:
    start = HTML.index("function buildDiff(")
    return HTML[start:HTML.index("let glinerResult", start)]


def test_diff_rows_do_not_call_the_second_model_an_llm():
    src = _diff_builder()
    assert "LLM:" not in src and "LLM only" not in src


def test_diff_rows_use_the_model_names_from_the_config():
    src = _diff_builder()
    assert "modelNames.left" in src and "modelNames.right" in src
    assert "modelNames.left = cfg.local_model_name" in HTML and "modelNames.right = cfg.remote_model_name" in HTML


def test_entity_name_cell_never_breaks_inside_a_word():
    # BM-186: `word-break:break-word` on a 120px cell split "Hospital" into "Hospita / l" in the Compare tab.
    row = HTML[HTML.index("const rows = (data.spans"):]
    cell = row[:row.index("</td>")]
    assert "word-break" not in cell and "max-width:120px" not in cell
