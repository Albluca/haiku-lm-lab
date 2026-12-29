"""CPU-only unit tests for `haiku_lab.themes` (100-theme taxonomy & fallbacks)."""

from pathlib import Path

import numpy as np

from haiku_lab.themes import (
    THEME_NAMES,
    THEME_PILLARS,
    THEME_TAXONOMY,
    compute_corpus_idf,
    extract_idf_keywords,
    render_taxonomy_markdown,
    score_topic_adherence,
    select_adaptive_themes,
    tag_haikus,
    tag_haikus_lexical,
)


def test_taxonomy_has_exact_100_unique_themes_across_10_pillars():
    assert len(THEME_PILLARS) == 10
    assert len(THEME_TAXONOMY) == 100
    assert len(set(THEME_NAMES)) == 100

    for pillar in THEME_PILLARS:
        items = [t for t in THEME_TAXONOMY if t.pillar == pillar]
        assert len(items) == 10, f"Pillar {pillar!r} has {len(items)} themes"
        for spec in items:
            assert spec.anchor_text.strip()
            assert spec.rationale.strip()
            assert len(spec.keywords) >= 6


def test_select_adaptive_themes_thresholds_and_margin():
    scores = np.zeros(len(THEME_TAXONOMY), dtype=np.float32)

    # Below 0.48 -> empty.
    scores[0] = 0.47
    assert select_adaptive_themes(scores) == ((), ())

    # Focused poem: top-1 >= 0.48, second below 0.52 -> 1 theme.
    scores = np.zeros(len(THEME_TAXONOMY), dtype=np.float32)
    scores[3] = 0.55
    scores[5] = 0.51
    names, vals = select_adaptive_themes(scores)
    assert names == (THEME_NAMES[3],)
    assert len(vals) == 1

    # Layered poem: 4 high scores within 0.06 margin -> capped at 3 themes.
    scores = np.zeros(len(THEME_TAXONOMY), dtype=np.float32)
    scores[3] = 0.62
    scores[5] = 0.59
    scores[50] = 0.57
    scores[43] = 0.56
    names, vals = select_adaptive_themes(scores)
    assert len(names) == 3
    assert names == (THEME_NAMES[3], THEME_NAMES[5], THEME_NAMES[50])
    assert vals[0] >= vals[1] >= vals[2]

    # Secondary score >= 0.52 but outside 0.06 margin -> dropped.
    scores = np.zeros(len(THEME_TAXONOMY), dtype=np.float32)
    scores[3] = 0.70
    scores[5] = 0.60
    names, _ = select_adaptive_themes(scores)
    assert names == (THEME_NAMES[3],)


def test_tag_haikus_lexical_and_auto_fallback():
    samples = [
        "White snow on the pine\nFrost covers the windowpane\nCold winter hush falls",
        "Steam curls from my mug\nWarm coffee wakes early dawn\nQuiet kitchen glow",
    ]
    themes, scores = tag_haikus_lexical(samples, max_themes=3)
    assert len(themes) == 2
    assert "snow & frost" in themes[0] or "winter" in themes[0]
    assert "coffee & tea" in themes[1]
    assert all(0.0 < s <= 1.0 for row in scores for s in row)

    t2, _, method = tag_haikus(samples, mode="lexical")
    assert method == "lexical"
    assert t2 == themes


def test_compute_corpus_idf_prefers_vivid_rare_nouns():
    corpus = [
        "everything passes silently\nunderneath the sky\nremembering days",
        "everything passes silently\nunderneath the clouds\nremembering rain",
        "everything passes silently\nremembering frost on pine\nthe pale moon rises",
    ]
    idf = compute_corpus_idf(corpus)
    # "moon" appears in 1/3 docs; "everything" & "remembering" appear in 3/3 docs.
    assert idf["moon"] > idf["everything"]
    assert idf["frost"] > idf["remembering"]

    kws = extract_idf_keywords(
        ["everything passes silently", "moon and frost underneath", "remembering"],
        idf_map=idf,
        max_words=2,
    )
    assert set(kws) == {"moon", "frost"}


def test_score_topic_adherence_lexical_orders_on_topic_above_off_topic():
    prompts = [
        "Write a haiku about winter snow and frost.",
        "Write a haiku about winter snow and frost.",
        "Write a haiku about winter snow and frost.",
    ]
    gens = [
        "White snow blankets pines\nCold winter frost grips the glass\nSilent ice remains",
        "Hot espresso steams\nLoud traffic jams city streets\nEmails pile high",
        "",
    ]
    scores, method = score_topic_adherence(prompts, gens, mode="lexical")
    assert method == "lexical"
    assert scores[0] > scores[1]
    assert scores[2] == 0.0


def test_docs_themes_taxonomy_matches_renderer():
    doc_path = Path(__file__).resolve().parent.parent / "docs" / "themes_taxonomy.md"
    assert doc_path.exists()
    assert doc_path.read_text(encoding="utf-8").strip() == render_taxonomy_markdown().strip()
