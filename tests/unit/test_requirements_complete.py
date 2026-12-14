"""Every third-party module the service imports must be listed in requirements.txt (round-2 review: `phonenumbers`)."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# import name -> name on PyPI, only where they differ
PYPI_NAME = {"yaml": "pyyaml", "dotenv": "python-dotenv", "presidio_analyzer": "presidio-analyzer",
             "presidio_anonymizer": "presidio-anonymizer", "sklearn": "scikit-learn", "bs4": "beautifulsoup4"}


def _service_files():
    files = [ROOT / f for f in ("app.py", "main.py", "config.py", "exceptions.py")]
    for d in ("pipeline", "strategies", "utils", "models"):
        files += sorted((ROOT / d).glob("*.py"))
    return files


def _imported_top_level(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _listed():
    out = set()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.add(re.split(r"[<>=!~\[; ]", line)[0].lower().replace("_", "-"))
    return out


def test_every_third_party_import_is_in_requirements():
    local = {p.stem for p in ROOT.glob("*.py")} | {p.name for p in ROOT.iterdir() if p.is_dir()}
    listed = _listed()
    missing = {}
    for f in _service_files():
        for mod in _imported_top_level(f):
            if mod in sys.stdlib_module_names or mod in local or mod == "__future__":
                continue
            pkg = PYPI_NAME.get(mod, mod).lower().replace("_", "-")
            if pkg not in listed:
                missing.setdefault(pkg, []).append(f.name)
    assert not missing, f"imported but not in requirements.txt: {missing}"
