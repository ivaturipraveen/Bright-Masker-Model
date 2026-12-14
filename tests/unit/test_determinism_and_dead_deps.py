"""BM-135: same text must always give the same language. BM-106: no requirement that nothing imports."""
import re
from pathlib import Path

from tests.unit.test_requirements_complete import ROOT, _imported_top_level, _service_files
from utils.text_utils import detect_language


def test_language_of_a_short_ambiguous_text_never_changes_between_calls():
    # "Hola ok" flips between languages when langdetect is unseeded.
    assert len({detect_language("Hola ok") for _ in range(60)}) == 1


def test_presidio_anonymizer_is_listed_only_if_some_service_file_imports_it():
    listed = re.search(r"^presidio-anonymizer\b", (ROOT / "requirements.txt").read_text(), re.M)
    used = any("presidio_anonymizer" in _imported_top_level(f) for f in _service_files())
    assert used or not listed
