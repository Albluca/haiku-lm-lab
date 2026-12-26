"""CPU unit tests for Gradio UI helper logic in `app/demo.py`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.demo import (  # noqa: E402
    MOCK_FALLBACK_HAIKU,
    MOCK_HAIKUS,
    format_syllable_breakdown,
    generate_haiku,
)
from haiku_lab.syllables import validate_haiku  # noqa: E402


def test_all_mock_haikus_pass_strict_575():
    assert validate_haiku(MOCK_FALLBACK_HAIKU).is_strict_575 is True
    for topic, poem in MOCK_HAIKUS.items():
        check = validate_haiku(poem)
        assert check.is_strict_575 is True, f"Mock haiku for {topic!r} failed: {check.line_counts}"


def test_generate_haiku_mock_and_breakdown_table():
    text, badge, breakdown_md, rows = generate_haiku("autumn rain", backend="mock")
    assert len(text.splitlines()) == 3
    assert "PASS 5-7-5" in badge
    assert "L1:" in breakdown_md
    assert len(rows) == 3
    assert [r[2] for r in rows] == [5, 7, 5]
    assert [r[3] for r in rows] == ["5", "7", "5"]


def test_badge_escapes_html_and_flags_failure():
    badge, _, rows = format_syllable_breakdown("<script>alert(1)</script>\ntoo short")
    assert "FAIL" in badge
    assert "<script>" not in badge
    assert len(rows) == 3  # missing 3rd line still rendered visibly
    assert all(isinstance(r[3], str) for r in rows)
