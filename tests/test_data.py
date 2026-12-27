"""Offline CPU unit tests for `haiku_lab.data` using mocked dataset rows."""

from haiku_lab.data import (
    canonical_dedup_key,
    curate_haiku_records,
    format_pretrain_sample,
    format_sft_pair,
    is_profane,
    split_records,
)


def test_profanity_filter_uses_word_boundaries():
    # Must catch standalone explicit words without false positives like "grass"/"class".
    assert is_profane("This shit just got real") is True
    assert is_profane("Soft grass hides the frost") is False
    assert is_profane("A classic bright morning") is False


def test_curate_handles_statworx_delimiters_noise_profanity_and_dedup():
    raw_rows = [
        # Valid strict 5-7-5 with statworx " / " delimiter and topic keywords.
        {"text": "Soft rain taps the glass. / Gold leaves drift down the wet street. / Cold wind wakes the night.", "keywords": "autumn rain"},
        # Duplicate of row 1 with different case/punctuation/newline delimiter.
        {"text": "soft rain taps the glass\nGOLD leaves drift down the wet street\ncold wind wakes the night!"},
        # Profanity -> must drop.
        {"text": "This shit just got real. / A big bright morning ahead. / Time to start again."},
        # Bracketed stage annotation noise (seen in statworx/haiku) -> must drop.
        {"text": "[Laugh] In the deep sea. / Waves roll far across the sand. / Cold wind wakes the night."},
        # Wrong line count -> must drop.
        {"text": "Soft rain taps the glass / Cold wind wakes the night"},
        # Non-5-7-5 (line 1 is 4 syllables) -> dropped when strict_575_only=True.
        {"text": "Rain taps the glass / Gold leaves drift down the wet street / Cold wind wakes the night"},
        # Empty row -> must drop.
        {"text": "   "},
    ]

    records, stats = curate_haiku_records(raw_rows, source_name="mock", strict_575_only=True)
    assert stats.raw_count == len(raw_rows)
    assert stats.retained_count == 1
    assert stats.dropped_duplicate == 1
    assert stats.dropped_profanity == 1
    assert stats.dropped_noise == 1
    assert stats.dropped_line_count == 1
    assert stats.dropped_non_575 == 1
    assert stats.dropped_empty_or_malformed == 1

    rec = records[0]
    assert rec.topic == "autumn rain"
    assert rec.is_strict_575 is True
    assert format_pretrain_sample(rec).startswith("<|topic|> autumn rain\n<|haiku|>\n")
    assert format_pretrain_sample(rec, include_topic=False).startswith("<|haiku|>\n")
    assert format_pretrain_sample(rec).endswith("\n<|end|>")

    sft = format_sft_pair(rec, seed=0)
    assert "autumn rain" in sft["prompt"]
    assert sft["completion"] == rec.text


def test_cross_source_dedup_and_deterministic_splits():
    a = {"text": "Pale moon lights the tide / Salt waves roll across dark sand / Stars drift on the foam"}
    b = {"text": "White flakes touch the pine / Deep hush wraps the frozen field / Boot tracks fade by noon"}
    c = {"text": "Pink blooms drift and spin / Warm breeze shakes the orchard branch / Soft grass hides the frost"}
    d = {"text": "Still light holds the sky / Soft winds pass through tall green pines / Night falls calm and clear"}

    seen: set[str] = set()
    r1, _ = curate_haiku_records([a, b, c, d], source_name="src1", seen_keys=seen)
    r2, s2 = curate_haiku_records([a], source_name="src2", seen_keys=seen)
    assert len(r1) == 4
    assert len(r2) == 0
    assert s2.dropped_duplicate == 1

    tr1, va1, te1 = split_records(r1, ratios=(0.5, 0.25, 0.25), seed=42)
    tr2, va2, te2 = split_records(r1, ratios=(0.5, 0.25, 0.25), seed=42)
    assert [canonical_dedup_key(r.lines) for r in tr1] == [canonical_dedup_key(r.lines) for r in tr2]
    assert len(tr1) + len(va1) + len(te1) == 4
    assert len(va1) == len(va2) == 1
    assert len(te1) == len(te2) == 1
