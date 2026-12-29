"""Offline CPU unit tests for `haiku_lab.data` using mocked dataset rows."""

from haiku_lab.data import (
    HaikuRecord,
    _record_from_dict,
    _record_to_dict,
    canonical_dedup_key,
    curate_haiku_records,
    enrich_splits_with_themes,
    format_pretrain_sample,
    format_sft_pair,
    is_profane,
    sample_multiview_pretrain_texts,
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


def test_enrich_splits_multiview_sampling_and_legacy_roundtrip():
    rows = [
        {"text": "White snow on the pine / Cold frost grips the windowpane / Silent winter dusk", "keywords": "frosty pine"},
        {"text": "Warm coffee steams bright / Morning dawn breaks quiet mist / Sipping from my mug"},
    ]
    recs, _ = curate_haiku_records(rows, source_name="mock", strict_575_only=False)
    tr, va, te = recs[:1], recs[1:], []
    method = enrich_splits_with_themes(tr, va, te, theme_tagger="lexical")
    assert method == "lexical"
    assert len(tr[0].themes) >= 1
    assert "frosty pine" in tr[0].keywords
    assert tr[0].topic == tr[0].themes[0]

    # Round-trip new v3 dict and verify backward compat with legacy v2 dict.
    d_new = _record_to_dict(tr[0])
    r_new = _record_from_dict(d_new)
    assert r_new.themes == tr[0].themes
    assert r_new.keywords == tr[0].keywords

    d_legacy = {k: v for k, v in d_new.items() if k not in ("themes", "theme_scores", "keywords")}
    r_legacy = _record_from_dict(d_legacy)
    assert r_legacy.themes == ()
    assert r_legacy.keywords == ()

    # Multi-view proportions over 2,000 draws from a rich 3-theme record.
    rich = HaikuRecord(
        lines=("White snow on the pine", "Cold frost grips the windowpane", "Silent winter dusk"),
        text="White snow on the pine\nCold frost grips the windowpane\nSilent winter dusk",
        topic="winter",
        themes=("winter", "snow & frost", "solitude"),
        theme_scores=(0.8, 0.78, 0.74),
        keywords=("windowpane", "pine"),
    )
    texts = sample_multiview_pretrain_texts([rich] * 2000, seed=7)
    n_drop = sum(1 for t in texts if t.startswith("<|haiku|>\n"))
    n_pair = sum(1 for t in texts if t.startswith("<|topic|>") and ", " in t.splitlines()[0])
    n_kw = sum(
        1
        for t in texts
        if t.startswith("<|topic|>") and any(k in t.splitlines()[0] for k in rich.keywords)
    )
    assert 0.11 <= n_drop / 2000 <= 0.19
    assert 0.20 <= n_pair / 2000 <= 0.30
    assert 0.11 <= n_kw / 2000 <= 0.19

    # SFT formatting alternates between 2-theme (even seed) and 1-theme (odd seed).
    sft_even = format_sft_pair(rich, seed=0)
    sft_odd = format_sft_pair(rich, seed=1)
    assert "winter" in sft_even["prompt"] and "snow & frost" in sft_even["prompt"]
    assert "winter" in sft_odd["prompt"] and "snow & frost" not in sft_odd["prompt"]
