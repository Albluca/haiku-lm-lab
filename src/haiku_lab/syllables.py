"""Deterministic English syllable counter and strict 5-7-5 haiku validator.

Why this module matters:
    Standard BPE tokenizers split English words by *character frequency*, not
    phonology. For example, `"extraordinary"` or `"cherry"` may break across
    arbitrary byte fragments, leaving base LLMs blind to actual spoken syllable
    counts. This module acts as the single source of truth across the whole
    repository:
      - Data curation (`data.py`) uses it to audit & filter datasets.
      - RL alignment (`rewards.py`) uses it as a verifiable, zero-hallucination
        reward oracle for GRPOTrainer.
      - Evaluation (`eval.py`) uses it to compute strict 5-7-5 pass rates and
        per-line syllable MAE.
      - The Gradio app (`app/demo.py`) uses it to render live per-line counts.

Design strategy:
    1. Primary lookup: CMU Pronouncing Dictionary (`cmudict`), where every
       vowel phoneme ends in a stress digit (`0`, `1`, or `2`). Counting digits
       gives the exact spoken syllable count for ~134k English words.
    2. Morphology & punctuation handling: smart-quote normalization, hyphen
       splitting, contraction lookup, and ARPAbet-aware possessive `'s`
       (adding +1 syllable *only* when the stem ends in a sibilant phoneme
       such as /s, z, ʃ, ʒ, tʃ, dʒ/, e.g. `rose's` = 2 vs. `cat's` = 1).
    3. Clean heuristic fallback: for out-of-vocabulary (OOV) words (neologisms,
       compound words like `doomscrolling`, poetic coinages), a rule-based
       vowel-group counter with silent-`e`, `-ed`, `-es`, and hiatus adjustments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

# Standard English haiku syllabic structure: 5 syllables, 7 syllables, 5 syllables.
DEFAULT_TARGET: tuple[int, int, int] = (5, 7, 5)

# Special tokens stripped before parsing model output into haiku lines.
_SPECIAL_TOKEN_RE = re.compile(r"<\|(?:haiku|end|pad|unk|topic|endoftext)\|>", re.IGNORECASE)

# Matches markdown fenced code blocks such as ```haiku\n...\n``` or ```\n...\n```.
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*|\s*```")

# Matches alphabetic word tokens, preserving leading/internal/trailing apostrophes
# and internal hyphens so elisions (`'twas`), contractions (`don't`), possessives
# (`nature's`), and compounds (`moon-lit`) are processed as structured units.
_WORD_TOKEN_RE = re.compile(r"'?[A-Za-z]+(?:['-][A-Za-z]+)*'?")

# Matches contiguous vowel clusters (including 'y', handled contextually below).
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

# ARPAbet sibilant phonemes that trigger an extra /ɪz/ syllable when adding `'s`
# (e.g., `rose` -> `R OW1 Z`, so `rose's` adds 1 syllable; `cat` -> `K AE1 T` adds 0).
_SIBILANT_PHONEMES: frozenset[str] = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})

# Orthographic sibilant endings used only as a fallback when a possessive stem is OOV.
_SIBILANT_SUFFIXES: tuple[str, ...] = ("s", "z", "x", "ch", "sh", "ce", "ge", "ze", "se")

# Short English words ending in silent-looking `-e` where the vowel IS spoken.
_SPOKEN_FINAL_E: frozenset[str] = frozenset(
    {
        "be", "he", "me", "we", "she", "the", "ye",
        "cafe", "acne", "recipe", "simile", "hyperbole", "epitome",
        "apostrophe", "catastrophe", "sesame", "adobe", "coyote", "karaoke",
    }
)


@dataclass(frozen=True)
class HaikuCheck:
    """Structured result of parsing and validating a candidate haiku string.

    Attributes:
        raw_text: Original unmodified text passed to `validate_haiku`.
        stripped_text: Text after removing special delimiters/code fences.
        lines: Non-empty parsed lines (expected length 3 for a valid haiku).
        line_counts: Syllable count for each line in `lines`.
        target: Expected syllable counts per line (default `(5, 7, 5)`).
        line_count_ok: True iff `len(lines) == len(target)`.
        is_strict_575: True iff `line_count_ok` and every line matches `target`.
        per_line_mae: Mean absolute syllable error across lines. When
            `len(lines) != len(target)`, missing/extra lines are penalized by
            the target count (for missing lines) or actual count (for extras)
            so callers always get a finite, comparable error score.
        oov_words: Words that were not found in `cmudict` and used the fallback
            heuristic. Useful for auditing dataset quality and edge cases.
        word_breakdowns: Per-line list of `(word, syllable_count, used_cmudict)`
            tuples, powering the live inspection table in `app/demo.py`.
    """

    raw_text: str
    stripped_text: str
    lines: tuple[str, ...]
    line_counts: tuple[int, ...]
    target: tuple[int, ...]
    line_count_ok: bool
    is_strict_575: bool
    per_line_mae: float
    oov_words: tuple[str, ...] = field(default_factory=tuple)
    word_breakdowns: tuple[tuple[tuple[str, int, bool], ...], ...] = field(default_factory=tuple)


@lru_cache(maxsize=1)
def _load_cmudict() -> dict[str, list[list[str]]]:
    """Lazily load and cache the CMU Pronouncing Dictionary in memory.

    Importing `cmudict` lazily avoids import-time overhead if a caller only
    imports constants or tests the heuristic fallback directly. If `cmudict` is
    not installed in the current environment, we return an empty dict so the
    module degrades gracefully to the heuristic counter (with a clear warning
    path via `oov_words`).
    """
    try:
        import cmudict  # type: ignore[import-untyped]

        return cmudict.dict()
    except ImportError:
        return {}


def _strip_stress(phoneme: str) -> str:
    """Remove trailing ARPAbet stress digits (`0`, `1`, `2`) from a phoneme."""
    return phoneme.rstrip("012")


def _count_phoneme_syllables(phonemes: list[str]) -> int:
    """Count syllables in an ARPAbet pronunciation list.

    Every vowel phoneme in CMUdict carries a lexical stress marker:
    `0` = no stress, `1` = primary stress, `2` = secondary stress.
    Consonants never carry digits, so counting digit-ending phonemes gives
    the exact phonological syllable count (e.g., `["HH", "AY1", "K", "UW2"]` -> 2).
    """
    return sum(1 for p in phonemes if p and p[-1].isdigit())


def _normalize_text(text: str) -> str:
    """Normalize typographic punctuation into clean ASCII equivalents.

    This prevents curly apostrophes (`’`) or em-dashes (`—`) from silently
    gluing two words together or causing false CMUdict misses.
    """
    return (
        text.replace("\u2019", "'")   # right single quote / smart apostrophe
        .replace("\u2018", "'")       # left single quote
        .replace("\u201c", '"')       # left double quote
        .replace("\u201d", '"')       # right double quote
        .replace("\u2014", " ")       # em-dash acts as a word separator
        .replace("\u2013", " ")       # en-dash acts as a word separator
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def _heuristic_syllables(word: str) -> int:
    """Rule-based English syllable estimator for out-of-vocabulary words.

    This is intentionally readable and deterministic (no ML/randomness):
      1. Handle short words (`len <= 3`) as 1 syllable (e.g., `cat`, `sky`, `awe`).
      2. Count contiguous vowel groups `[aeiouy]+`.
      3. Adjust for silent trailing `-e` (keeping syllabic `-le`, e.g. `maple`).
      4. Adjust for silent `-ed` past tense (keeping `-ted`/`-ded`, e.g. `folded`).
      5. Adjust for silent `-es` plural/verb ending (keeping sibilant `-es`).
      6. Account for common vowel hiatus pairs (`quiet`, `lion`, `poem`, `area`).
      7. Handle leading `y-` (consonantal in `yellow`, `yes`) so it isn't double-counted.
      8. Clamp to at least `1` syllable for any non-empty alphabetic word.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if w in _SPOKEN_FINAL_E:
        # Count vowel groups directly for known exceptions where final 'e' is spoken.
        return max(1, len(_VOWEL_GROUP_RE.findall(w)))
    if len(w) <= 3:
        return 1

    # Remove a word-initial 'y' because it acts as a consonant (e.g. `young`, `yarn`).
    core = w[1:] if w.startswith("y") else w

    # Step 1: baseline count of contiguous vowel clusters.
    count = len(_VOWEL_GROUP_RE.findall(core))

    # Step 2: silent trailing 'e' subtraction.
    # Keep '-le' when preceded by a consonant (`table`, `gentle`, `candle`),
    # because the 'l' becomes syllabic /əl/.
    if core.endswith("e"):
        if core.endswith("le") and len(core) > 2 and core[-3] not in "aeiouy":
            pass
        elif core.endswith(("ee", "oe", "ye", "ae")):
            # Long vowel digraphs at end (`tree`, `shoe`, `eye` handled carefully).
            if core == "eye":
                count -= 1
        else:
            count -= 1

    # Step 3: silent '-ed' ending (e.g., `walked`, `jumped`, `whispered`).
    # Keep the syllable after 't' or 'd' (`started`, `landed`, `faded`).
    if core.endswith("ed") and len(core) > 3 and core[-3] not in "tdaeiouy":
        count -= 1

    # Step 4: silent '-es' ending (e.g., `waves`, `pines`, `breezes` excepted).
    # Keep the syllable when preceded by a sibilant or syllabic '-les'.
    if core.endswith("es") and len(core) > 3:
        stem = core[:-2]
        if stem.endswith("l") and len(stem) > 1 and stem[-2] not in "aeiouy":
            # e.g., `ripples`, `candles`
            pass
        elif not stem.endswith(("s", "z", "x", "ch", "sh", "c", "g")):
            if not stem.endswith(("a", "e", "i", "o", "u")):
                count -= 1

    # Step 5: split common vowel hiatus pairs (two adjacent vowels spoken apart).
    # Avoid firing on common silent/single-vowel patterns like `-tion`, `-sion`,
    # `-cious`, or `-tial` where the 'i' palatalizes the consonant instead.
    if re.search(r"(?:ia|iu|eo|ua|uo)", core) and not re.search(r"[ct]ia|[ct]io|sio|gio", core):
        count += 1
    if "io" in core and not re.search(r"(?:tion|sion|cion|gio|xio)", core):
        count += 1
    if "oa" in core and re.search(r"oasis|koala|boa|croat", core):
        count += 1
    if "ie" in core and re.search(r"quiet|diet|client|science|orient|alien|variety|society", core):
        count += 1

    # Step 6: trailing '-ism' / '-asm' sounds like two syllables (`prism`, `chasm`).
    if core.endswith(("ism", "asm")):
        count += 1

    return max(1, count)


def _ends_in_sibilant(stem: str, cmu: dict[str, list[list[str]]]) -> bool:
    """Return True if `stem` ends in a sibilant sound (/s, z, ʃ, ʒ, tʃ, dʒ/)."""
    if stem in cmu and cmu[stem]:
        last_phone = _strip_stress(cmu[stem][0][-1])
        return last_phone in _SIBILANT_PHONEMES
    # Fallback orthographic check if stem itself is OOV.
    return stem.endswith(_SIBILANT_SUFFIXES)


def count_word_syllables_detailed(
    word: str,
    mode: str = "primary",
) -> tuple[tuple[int, ...], bool]:
    """Count syllables for a single word and report whether CMUdict was used.

    Args:
        word: A single word token (may contain punctuation, hyphens, or apostrophes).
        mode: `"primary"` returns a 1-tuple using the canonical pronunciation
            (fully deterministic for RL rewards and auditing). `"all"` returns
            all unique pronunciation counts listed in CMUdict (e.g., `"fire"`
            can be `(1, 2)` in American English).

    Returns:
        `(counts_tuple, used_cmudict)` where `counts_tuple` is a sorted tuple
        of positive syllable counts (or `(0,)` for empty/non-alphabetic input).
    """
    cleaned = _normalize_text(word).strip()
    # Strip outer punctuation while preserving apostrophes (e.g. `'twas`, `roses'`).
    cleaned = re.sub(r"^[^A-Za-z']+|[^A-Za-z']+$", "", cleaned)
    if not cleaned or not re.search(r"[A-Za-z]", cleaned):
        return (0,), True

    lower = cleaned.lower()
    cmu = _load_cmudict()

    # 1. Exact CMUdict lookup (catches contractions & elisions like `don't`, `'twas`).
    if lower in cmu:
        counts = sorted({_count_phoneme_syllables(p) for p in cmu[lower]})
        if mode == "primary":
            return (_count_phoneme_syllables(cmu[lower][0]),), True
        return tuple(counts), True

    # 2. Hyphenated compounds (e.g., `cherry-red`, `moon-lit`, `twenty-one`).
    # We check exact CMUdict *above* first in case a compound has a custom entry.
    if "-" in lower:
        parts = [p for p in lower.split("-") if p]
        if not parts:
            return (0,), True
        part_results = [count_word_syllables_detailed(p, mode=mode) for p in parts]
        all_cmu = all(flag for _, flag in part_results)
        if mode == "primary":
            return (sum(counts[0] for counts, _ in part_results),), all_cmu
        # Combine possible counts across hyphenated parts via Cartesian sum.
        totals: set[int] = {0}
        for counts, _ in part_results:
            totals = {t + c for t in totals for c in counts}
        return tuple(sorted(totals)), all_cmu

    # 3. Possessive `'s` (e.g., `nature's`, `rose's`, `cat's`).
    if lower.endswith("'s") and len(lower) > 2:
        stem = lower[:-2]
        stem_counts, stem_in_cmu = count_word_syllables_detailed(stem, mode=mode)
        extra = 1 if _ends_in_sibilant(stem, cmu) else 0
        return tuple(c + extra for c in stem_counts), stem_in_cmu

    # 4. Plural possessive or single-quote wrapper trailing apostrophe (`roses'`).
    if lower.endswith("'") and len(lower) > 1:
        return count_word_syllables_detailed(lower.rstrip("'"), mode=mode)

    # 5. Leading elided or single-quote wrapper apostrophe (`'neath`, `'Always`).
    if lower.startswith("'") and len(lower) > 1:
        return count_word_syllables_detailed(lower.lstrip("'"), mode=mode)

    # 6. Heuristic fallback for genuine OOV words (neologisms, rare proper nouns).
    return (_heuristic_syllables(lower),), False


def count_word_syllables(word: str) -> int:
    """Return the deterministic primary syllable count for a single word."""
    counts, _ = count_word_syllables_detailed(word, mode="primary")
    return counts[0]


def count_line_syllables(line: str) -> tuple[int, list[str], list[tuple[str, int, bool]]]:
    """Count total syllables in a single line of poetry.

    Returns:
        `(total_syllables, oov_words, breakdown)` where `breakdown` contains
        `(raw_token, syllable_count, used_cmudict)` for every alphabetic token.
    """
    normalized = _normalize_text(line)
    tokens = _WORD_TOKEN_RE.findall(normalized)
    total = 0
    oov_words: list[str] = []
    breakdown: list[tuple[str, int, bool]] = []

    for tok in tokens:
        counts, used_cmu = count_word_syllables_detailed(tok, mode="primary")
        sylls = counts[0]
        total += sylls
        if not used_cmu:
            oov_words.append(tok)
        breakdown.append((tok, sylls, used_cmu))

    return total, oov_words, breakdown


def _strip_wrappers(text: str) -> str:
    """Remove special model delimiters and markdown code fences from raw output."""
    cleaned = _normalize_text(text)
    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)
    cleaned = _CODE_FENCE_RE.sub("", cleaned)
    return cleaned.strip()


def parse_haiku_lines(text: str) -> list[str]:
    """Parse candidate haiku text into a clean list of non-empty lines.

    Important design choice (strictness):
        - Normalizes `" / "`, `" | "`, `"$"` (used in several 333K haiku dumps),
          and compact `"a/b/c"` inline separators **only** when the text is a
          single physical line (`statworx/haiku` uses `" / "`).
        - Does **NOT** silently strip conversational filler like
          `"Sure! Here is a haiku:"`. If an instruction-tuned LLM adds preamble
          chatter, those extra lines remain visible so both evaluation metrics
          and GRPO rewards penalize non-compliant formatting.
    """
    cleaned = _strip_wrappers(text)
    if not cleaned:
        return []

    if "\n" not in cleaned:
        if " / " in cleaned:
            raw_lines = cleaned.split(" / ")
        elif " | " in cleaned:
            raw_lines = cleaned.split(" | ")
        elif cleaned.count("$") >= 2:
            raw_lines = cleaned.split("$")
        elif cleaned.count("/") == 2:
            raw_lines = cleaned.split("/")
        else:
            raw_lines = [cleaned]
    else:
        raw_lines = cleaned.split("\n")

    lines: list[str] = []
    for line in raw_lines:
        # Strip outer whitespace and stray surrounding quotes/bullets left by formatting.
        stripped = line.strip().strip('"').strip()
        if stripped:
            lines.append(stripped)
    return lines


def _compute_per_line_mae(counts: tuple[int, ...], target: tuple[int, ...]) -> float:
    """Compute Mean Absolute Syllable Error across target and actual lines.

    If `len(counts) == len(target)` (the normal 3-line case), this is simply:
        `mean(|c_i - t_i| for i in 0..2)`
    If lines are missing or extra, each missing line incurs error `t_i` and each
    extra line incurs error `c_i`, divided by `max(len(counts), len(target))`.
    That guarantees a finite, strictly increasing penalty for wrong line counts.
    """
    n = max(len(counts), len(target), 1)
    total_err = 0
    for i in range(n):
        c = counts[i] if i < len(counts) else 0
        t = target[i] if i < len(target) else 0
        total_err += abs(c - t)
    return total_err / n


def validate_haiku(
    text: str,
    target: tuple[int, int, int] = DEFAULT_TARGET,
    allow_alt_pronunciations: bool = False,
) -> HaikuCheck:
    """Parse and strictly validate a candidate English haiku against 5-7-5.

    Args:
        text: Raw model output or dataset text.
        target: Expected syllable counts per line (default `(5, 7, 5)`).
        allow_alt_pronunciations: If `False` (default, recommended for RL and
            reproducible benchmarks), every word uses its primary CMUdict
            pronunciation. If `True`, a line counts as matching `target[i]` if
            *any* combination of valid CMUdict pronunciations sums to `target[i]`
            (helpful for literary inspection of ambiguous words like `"fire"` or
            `"flower"`).

    Returns:
        Populated `HaikuCheck` dataclass.
    """
    stripped = _strip_wrappers(text)
    lines = tuple(parse_haiku_lines(text))

    counts_list: list[int] = []
    all_oov: list[str] = []
    all_breakdowns: list[tuple[tuple[str, int, bool], ...]] = []
    line_matches: list[bool] = []

    for idx, line in enumerate(lines):
        total, oov, breakdown = count_line_syllables(line)
        counts_list.append(total)
        all_oov.extend(oov)
        all_breakdowns.append(tuple(breakdown))

        if idx < len(target):
            if allow_alt_pronunciations and total != target[idx]:
                # Compute reachable syllable totals via simple set DP over tokens.
                tokens = _WORD_TOKEN_RE.findall(_normalize_text(line))
                possible: set[int] = {0}
                for tok in tokens:
                    alt_counts, _ = count_word_syllables_detailed(tok, mode="all")
                    possible = {p + c for p in possible for c in alt_counts}
                line_matches.append(target[idx] in possible)
            else:
                line_matches.append(total == target[idx])

    line_counts = tuple(counts_list)
    line_count_ok = len(lines) == len(target)
    is_strict = line_count_ok and all(line_matches) and len(line_matches) == len(target)
    mae = _compute_per_line_mae(line_counts, target)

    return HaikuCheck(
        raw_text=text,
        stripped_text=stripped,
        lines=lines,
        line_counts=line_counts,
        target=target,
        line_count_ok=line_count_ok,
        is_strict_575=is_strict,
        per_line_mae=mae,
        oov_words=tuple(all_oov),
        word_breakdowns=tuple(all_breakdowns),
    )


def format_syllable_report(check: HaikuCheck) -> str:
    """Format a human-readable multi-line diagnostic report for notebooks/logs."""
    badge = "PASS 5-7-5" if check.is_strict_575 else "FAIL"
    header = f"[{badge}] lines={len(check.lines)} counts={list(check.line_counts)} mae={check.per_line_mae:.2f}"
    body = [
        f"  L{i + 1} ({check.line_counts[i]}/{check.target[i] if i < len(check.target) else '-'}): {line}"
        for i, line in enumerate(check.lines)
    ]
    if check.oov_words:
        body.append(f"  OOV fallback words: {', '.join(check.oov_words)}")
    return "\n".join([header, *body])
