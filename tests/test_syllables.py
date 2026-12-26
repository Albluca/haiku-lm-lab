"""CPU unit tests for `haiku_lab.syllables`.

Covers:
  - Known strict 5-7-5 haikus (and off-by-one failures).
  - Punctuation, smart apostrophes, em-dashes, contractions, possessives.
  - Hyphenated compound splitting.
  - Out-of-vocabulary (OOV) heuristic fallback.
  - `statworx/haiku` inline `" / "` delimiter normalization.
  - Strict mode keeping conversational preamble lines so LLMs are penalized.
"""

from haiku_lab.syllables import (
    count_line_syllables,
    count_word_syllables,
    count_word_syllables_detailed,
    format_syllable_report,
    parse_haiku_lines,
    validate_haiku,
)


def test_strict_575_passes():
    poem = (
        "Soft rain taps the glass\n"
        "Gold leaves drift down the wet street\n"
        "Cold wind wakes the night"
    )
    check = validate_haiku(poem)
    assert check.line_count_ok is True
    assert check.line_counts == (5, 7, 5)
    assert check.is_strict_575 is True
    assert check.per_line_mae == 0.0


def test_off_by_one_fails_with_exact_mae():
    # Line 1 has 4 syllables ("Rain taps the glass"), lines 2 & 3 match 7 and 5.
    poem = (
        "Rain taps the glass\n"
        "Gold leaves drift down the wet street\n"
        "Cold wind wakes the night"
    )
    check = validate_haiku(poem)
    assert check.line_count_ok is True
    assert check.line_counts == (4, 7, 5)
    assert check.is_strict_575 is False
    assert abs(check.per_line_mae - (1.0 / 3.0)) < 1e-6


def test_slash_and_dollar_delimiters_and_special_tokens_are_normalized():
    raw = "<|haiku|> Soft rain taps the glass. / Gold leaves drift down the wet street! / Cold wind wakes the night. <|end|>"
    assert len(parse_haiku_lines(raw)) == 3
    assert validate_haiku(raw).is_strict_575 is True

    dollar_raw = "Soft rain taps the glass $ Gold leaves drift down the wet street $ Cold wind wakes the night"
    assert validate_haiku(dollar_raw).is_strict_575 is True


def test_chatter_preamble_counts_as_extra_line_in_strict_mode():
    raw = (
        "Sure! Here is a haiku for you:\n"
        "Soft rain taps the glass\n"
        "Gold leaves drift down the wet street\n"
        "Cold wind wakes the night"
    )
    check = validate_haiku(raw)
    assert len(check.lines) == 4
    assert check.line_count_ok is False
    assert check.is_strict_575 is False


def test_contractions_elisions_and_possessives():
    # Smart apostrophe normalization + leading elision + sibilant possessive check.
    assert count_word_syllables("don\u2019t") == 1
    assert count_word_syllables("it's") == 1
    assert count_word_syllables("'twas") == 1
    assert count_word_syllables("'Always") == 2
    assert count_word_syllables("cat's") == 1
    assert count_word_syllables("nature's") == 2
    assert count_word_syllables("rose's") == 2


def test_hyphenated_words_and_em_dash():
    assert count_word_syllables("moon-lit") == 2
    total, _, _ = count_line_syllables("Quiet—moon-lit pines")
    # Quiet(2) + moon(1) + lit(1) + pines(1) = 5
    assert total == 5


def test_oov_heuristic_fallback_is_deterministic_and_positive():
    counts, used_cmu = count_word_syllables_detailed("quxblorp")
    assert used_cmu is False
    assert counts[0] >= 1

    # Compound poetic coinage absent from CMUdict.
    doom_counts, doom_cmu = count_word_syllables_detailed("doomscrolling")
    assert doom_cmu is False
    assert doom_counts[0] >= 2


def test_empty_input_and_report_formatting():
    check = validate_haiku("   \n  ")
    assert check.lines == ()
    assert check.is_strict_575 is False
    assert check.per_line_mae > 0.0
    report = format_syllable_report(validate_haiku("Soft rain taps the glass\nGold leaves drift down the wet street\nCold wind wakes the night"))
    assert "PASS 5-7-5" in report
