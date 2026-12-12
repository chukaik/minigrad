"""The README's generated blocks must match the committed results files."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402


def test_readme_is_generated_from_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert make_tables.build(readme) == readme, "run: python scripts/make_tables.py"


def test_readme_table_matches_summary_md():
    rows = make_tables.load_rows()
    summary = (ROOT / "results" / "summary.md").read_text(encoding="utf-8")
    for line in make_tables.results_table(rows) + make_tables.slowdown_table(rows):
        assert line in summary
