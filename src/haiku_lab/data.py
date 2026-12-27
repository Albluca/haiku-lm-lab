"""Dataset curation, filtering, auditing, deduplication, and splitting pipeline.

Verified Hugging Face dataset schemas handled here:
    - `statworx/haiku` (~49k rows):
        Columns: `source`, `text` (" / "-delimited lines), `text_phonemes`,
        `keywords` (natural topic phrase!), `keyword_phonemes`, `gruen_score`,
        `text_punc`. NOTE: contains profanity, slurs, and `[Laugh]` annotations,
        so filtering is mandatory before training.
    - `taucris/haiku_333K` (~333k rows):
        Schema is auto-detected defensively (`text`, `haiku`, `poem`, or
        multi-column line triplets `0`/`1`/`2` or `line1`/`line2`/`line3`).
    - `davanstrien/haiku_prompts` (4,303 rows):
        Single column `instructions` — used as our held-out topic eval set.
    - `davanstrien/haiku_dpo`:
        Columns include `question`, `chosen`, `rejected`, `chosen_score`,
        `rejected_score`, `difference_in_score`, `tie`. We re-audit `chosen`
        with our deterministic `syllables.validate_haiku` rather than blindly
        trusting upstream rule scores.

All core functions (`curate_haiku_records`, `split_records`, formatters) work
on plain Python dicts/iterables so unit tests stay fast, offline, and repeatable.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .syllables import DEFAULT_TARGET, parse_haiku_lines, validate_haiku

# Re-use canonical delimiter tokens defined in package root (duplicated locally
# as literals only if imported standalone to avoid circular imports).
PAD_TOKEN = "<|pad|>"
HAIKU_BOS = "<|haiku|>"
HAIKU_EOS = "<|end|>"
TOPIC_TOKEN = "<|topic|>"

logger = logging.getLogger(__name__)

# Compiled URL, HTML tag, and bracketed stage-note detectors.
# Real rows in `statworx/haiku` contain noise such as `[Laugh]` or `[Sacraments]`.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_BRACKET_NOTE_RE = re.compile(r"\[[^\]]*\]")
_EXCESS_PUNCT_RE = re.compile(r"[!?.,*~_=#@$%^&]{3,}")
_ALPHA_RE = re.compile(r"[A-Za-z]")
_NON_WORD_DEDUP_RE = re.compile(r"[^a-z0-9\s]")

# Conservative, dependency-free word-boundary profanity / slur / NSFW blocklist
# tailored for cleaning public web-scraped haiku corpora (e.g., `statworx/haiku`)
# while minimizing false positives on innocent words (e.g. `ass` is matched with
# `\b` so `grass`/`pass`/`class` are never flagged!).
_PROFANITY_TERMS: tuple[str, ...] = (
    "fuck", "fucked", "fucker", "fucking", "fucks", "motherfucker",
    "shit", "shitty", "bullshit", "bitch", "bitches", "bastard",
    "ass", "asshole", "asses", "dick", "dicks", "cock", "cocks",
    "pussy", "cunt", "cunts", "penis", "vagina", "boner", "dildo",
    "slut", "whore", "nigger", "nigga", "fag", "faggot", "retard",
    "retarded", "rape", "raped", "rapist", "cum", "jizz", "porn",
    "piss", "crap", "tits", "boobs", "jack off", "blowjob",
)
_PROFANITY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _PROFANITY_TERMS) + r")\b",
    re.IGNORECASE,
)

# Fallback offline evaluation prompts used ONLY when `SMOKE_TEST` runs offline
# or if Hugging Face Hub is unreachable. All 20 prompts are pure haiku topics.
OFFLINE_FALLBACK_PROMPTS: tuple[str, ...] = (
    "Write a haiku about autumn rain falling on a quiet street.",
    "Compose a haiku about a paper lantern glowing at dusk.",
    "Write a haiku about morning frost on pine needles.",
    "Create a haiku about ocean waves under a pale moon.",
    "Write a haiku about the first cup of coffee at dawn.",
    "Compose a haiku about fireflies drifting over tall grass.",
    "Write a haiku about a stray cat sleeping in warm sunlight.",
    "Create a haiku about snow resting on bamboo leaves.",
    "Write a haiku about a thunderstorm passing over distant hills.",
    "Compose a haiku about cherry blossoms carried by the wind.",
    "Write a haiku about an old library full of dusty books.",
    "Create a haiku about a lighthouse beam crossing dark fog.",
    "Write a haiku about fallen maple leaves on stone steps.",
    "Compose a haiku about crickets singing on a summer night.",
    "Write a haiku about steam rising from a porcelain teacup.",
    "Create a haiku about a wooden boat drifting on a still lake.",
    "Write a haiku about sparrows chattering beneath the eaves.",
    "Compose a haiku about clouds reflected in flooded rice fields.",
    "Write a haiku about starlight shining above a silent desert.",
    "Create a haiku about fresh bread cooling on a windowsill.",
)


@dataclass
class HaikuRecord:
    """One cleaned, audited haiku sample ready for pretraining or SFT formatting."""

    lines: tuple[str, str, str]
    text: str                    # newline-joined 3-line haiku
    topic: str | None = None     # optional topic/keywords (e.g., from statworx/haiku)
    source: str = "unknown"      # originating dataset identifier
    syllables: tuple[int, int, int] = DEFAULT_TARGET
    is_strict_575: bool = True
    oov_count: int = 0


@dataclass
class CurationStats:
    """Exact raw-vs-retained accounting logged at the end of every curation run."""

    raw_count: int = 0
    dropped_empty_or_malformed: int = 0
    dropped_profanity: int = 0
    dropped_noise: int = 0
    dropped_line_count: int = 0
    dropped_non_575: int = 0
    dropped_duplicate: int = 0
    retained_count: int = 0

    @property
    def retention_rate(self) -> float:
        """Fraction of raw rows retained after all filters (`0.0` if empty)."""
        return (self.retained_count / self.raw_count) if self.raw_count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize stats (including computed retention_rate) for JSON/logging."""
        data = asdict(self)
        data["retention_rate"] = round(self.retention_rate, 4)
        return data

    def summary(self) -> str:
        """Human-readable audit summary for notebook outputs."""
        return (
            f"Curation audit: raw={self.raw_count:,} | "
            f"retained={self.retained_count:,} ({self.retention_rate * 100:.1f}%) | "
            f"dropped: empty={self.dropped_empty_or_malformed:,}, "
            f"profanity={self.dropped_profanity:,}, "
            f"noise={self.dropped_noise:,}, "
            f"bad_lines={self.dropped_line_count:,}, "
            f"non_575={self.dropped_non_575:,}, "
            f"dup={self.dropped_duplicate:,}"
        )


def is_profane(text: str, extra_terms: Sequence[str] | None = None) -> bool:
    """Return True if `text` matches the built-in or user-supplied profanity list."""
    if _PROFANITY_RE.search(text):
        return True
    if extra_terms:
        pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(t) for t in extra_terms) + r")\b",
            re.IGNORECASE,
        )
        return bool(pattern.search(text))
    return False


def is_noisy(
    text: str,
    lines: Sequence[str],
    *,
    max_words_per_line: int = 12,
    min_total_words: int = 4,
    max_non_ascii_ratio: float = 0.08,
) -> bool:
    """Detect non-haiku web artifacts, markup, or degenerate formatting."""
    if _URL_RE.search(text) or _HTML_RE.search(text) or _BRACKET_NOTE_RE.search(text):
        return True
    if _EXCESS_PUNCT_RE.search(text):
        return True

    # Reject heavily non-ASCII strings (e.g., mojibake, non-English haikus).
    if text:
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        if non_ascii / len(text) > max_non_ascii_ratio:
            return True

    total_words = 0
    for line in lines:
        words = line.split()
        # Note: single-word 5-syllable lines like "Ozymandias." are valid poetry,
        # so we allow >=1 word per line and enforce `min_total_words` across the poem.
        if not words or len(words) > max_words_per_line:
            return True
        if not _ALPHA_RE.search(line):
            # Reject lines that are pure digits or symbols.
            return True
        total_words += len(words)

    return total_words < min_total_words


def canonical_dedup_key(lines: Sequence[str]) -> str:
    """Build a punctuation- and case-insensitive key for cross-source deduplication.

    Example: `"Old silent pond! / A frog jumps..."` and `"old silent pond\na frog jumps..."`
    hash to the exact same key so duplicates between `taucris/haiku_333K` and
    `statworx/haiku` never leak across train/val/test splits.
    """
    joined = " ".join(lines).lower()
    stripped = _NON_WORD_DEDUP_RE.sub("", joined)
    return " ".join(stripped.split())


def extract_haiku_text(row: dict[str, Any]) -> str | None:
    """Extract raw haiku text from a dataset row regardless of exact column names."""
    # 1. Common single-column names (string OR list/tuple of 3 line strings).
    for key in ("text", "haiku", "poem", "content", "completion", "haikus", "verse", "lines"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, str) for x in val):
            joined = "\n".join(x.strip() for x in val if x.strip())
            if joined:
                return joined

    # 2. Common three-column triplet layouts (e.g., `0/1/2`, `line1/line2/line3`, integer keys).
    triplets: tuple[tuple[Any, Any, Any], ...] = (
        ("line1", "line2", "line3"),
        ("line_1", "line_2", "line_3"),
        ("l1", "l2", "l3"),
        ("0", "1", "2"),
        (0, 1, 2),
        ("first", "second", "third"),
    )
    for k1, k2, k3 in triplets:
        if all(isinstance(row.get(k), str) and str(row.get(k)).strip() for k in (k1, k2, k3)):
            return f"{row[k1].strip()}\n{row[k2].strip()}\n{row[k3].strip()}"

    # 3. Defensive fallback for datasets with an unexpected single primary text column.
    ignore_meta = {"id", "idx", "index", "source", "author", "keywords", "topic", "theme", "label", "hash"}
    str_vals = [
        v.strip()
        for k, v in row.items()
        if str(k).lower() not in ignore_meta and isinstance(v, str) and len(v.strip()) >= 10
    ]
    if len(str_vals) == 1:
        return str_vals[0]

    return None


def extract_topic(row: dict[str, Any]) -> str | None:
    """Extract an optional topic/keyword phrase (present in `statworx/haiku`)."""
    for key in ("keywords", "topic", "theme", "prompt"):
        val = row.get(key)
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned and not is_profane(cleaned) and not _BRACKET_NOTE_RE.search(cleaned):
                return cleaned
    return None


# Compact dependency-free English stopword list used to extract salient topic
# keywords for haiku corpora that lack explicit topic metadata (e.g., `taucris/haiku_333K`)
# and for distilling concise topics out of `davanstrien/haiku_prompts` instructions.
_TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "has", "have", "had", "his", "how",
        "its", "may", "new", "now", "old", "see", "two", "way", "who", "did",
        "get", "got", "let", "put", "say", "she", "too", "use", "with", "from",
        "that", "this", "they", "them", "then", "than", "when", "what", "will",
        "into", "your", "more", "some", "such", "only", "over", "also", "back",
        "been", "come", "could", "does", "down", "each", "even", "find", "from",
        "give", "good", "here", "just", "keep", "know", "like", "long", "look",
        "made", "make", "many", "most", "much", "must", "near", "need", "never",
        "next", "once", "other", "part", "same", "should", "still", "take",
        "tell", "their", "there", "these", "thing", "think", "those", "though",
        "through", "under", "until", "upon", "very", "want", "well", "were",
        "where", "which", "while", "would", "after", "again", "against", "about",
        "above", "across", "along", "always", "among", "another", "around",
        "because", "before", "behind", "below", "between", "both", "during",
        "every", "myself", "yourself", "himself", "herself", "itself", "ours",
        "shall", "cannot", "dont", "cant", "wont", "isnt", "arent", "wasnt",
        "werent", "havent", "hasnt", "hadnt", "didnt", "doesnt", "wouldnt",
        "couldnt", "shouldnt", "thats", "theres", "heres", "whats", "whos",
        "write", "compose", "create", "craft", "generate", "poem", "haiku",
        "about", "three", "line", "lines", "syllable", "syllables", "inspired",
        "capturing", "describing", "focusing", "strict", "reply", "output",
        "only", "please", "give", "using", "based", "theme", "topic",
    }
)
_TOPIC_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def infer_topic_keywords(lines: Sequence[str], *, max_words: int = 2) -> str | None:
    """Infer a concise 1–`max_words` lowercase topic phrase from a haiku's text.

    Picks the longest distinct non-stopword content words (breaking ties by
    first appearance) so vivid imagery words (e.g., `"windowpanes"`, `"blossoms"`)
    are preferred over generic function words.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for word in _TOPIC_WORD_RE.findall(line.lower()):
            if word in _TOPIC_STOPWORDS or word in seen:
                continue
            seen.add(word)
            candidates.append(word)
    if not candidates:
        return None
    # Stable sort by descending word length keeps earlier words on ties.
    ranked = sorted(candidates, key=len, reverse=True)[:max_words]
    # Restore natural reading order as they appeared in the haiku.
    chosen = [w for w in candidates if w in ranked]
    return " ".join(chosen)


def extract_prompt_topic(prompt_text: str, *, max_words: int = 3) -> str:
    """Extract a concise topic string from an instruction prompt for the SLM.

    Example:
        `"Write a haiku about morning frost on pine needles."`
        -> `"morning frost pine"`
    """
    lower = prompt_text.lower()
    # Focus on the phrase after common lead-ins when present.
    m = re.search(r"\b(?:about|on|of|for|inspired by|capturing|describing)\s+(.+)", lower)
    clause = m.group(1) if m else lower
    # Strip trailing instructions after the first sentence.
    clause = re.split(r"[.;!?]", clause, maxsplit=1)[0]
    words: list[str] = []
    seen: set[str] = set()
    for w in _TOPIC_WORD_RE.findall(clause):
        if w in _TOPIC_STOPWORDS or w in seen:
            continue
        seen.add(w)
        words.append(w)
        if len(words) >= max_words:
            break
    return " ".join(words) if words else "nature"


def format_topic_prompt(topic: str) -> str:
    """Format a topic conditioning prefix ending at `<|haiku|>\\n` for inference."""
    clean = " ".join(topic.strip().split())
    return f"{TOPIC_TOKEN} {clean}\n{HAIKU_BOS}\n"


def curate_haiku_records(
    raw_rows: Iterable[dict[str, Any]],
    *,
    source_name: str = "unknown",
    strict_575_only: bool = True,
    filter_profanity: bool = True,
    extra_profanity_terms: Sequence[str] | None = None,
    max_oov_words: int | None = None,
    allow_alt_pronunciations: bool = False,
    infer_missing_topics: bool = True,
    seen_keys: set[str] | None = None,
) -> tuple[list[HaikuRecord], CurationStats]:
    """Clean, filter, audit for 5-7-5, and deduplicate raw haiku rows.

    Passing a shared `seen_keys` set across multiple sources (e.g., first
    `statworx/haiku`, then `taucris/haiku_333K`) ensures zero overlap between
    datasets **and** lets us prioritize cleaner/topic-tagged rows first.
    """
    stats = CurationStats()
    records: list[HaikuRecord] = []
    dedup = seen_keys if seen_keys is not None else set()

    for row in raw_rows:
        stats.raw_count += 1
        raw_text = extract_haiku_text(row) if isinstance(row, dict) else (str(row) if row else None)
        if not raw_text or not raw_text.strip():
            stats.dropped_empty_or_malformed += 1
            continue

        # Step 1: Profanity check on raw text before parsing.
        if filter_profanity and is_profane(raw_text, extra_terms=extra_profanity_terms):
            stats.dropped_profanity += 1
            continue

        # Step 2: Parse into non-empty lines (normalizing " / " from statworx/haiku).
        lines = parse_haiku_lines(raw_text)
        if len(lines) != 3:
            stats.dropped_line_count += 1
            continue

        # Step 3: Structural noise check (URLs, HTML, [Laugh], excessive punct, length).
        if is_noisy(raw_text, lines):
            stats.dropped_noise += 1
            continue

        # Step 4: Deterministic 5-7-5 syllable audit.
        check = validate_haiku(
            "\n".join(lines),
            target=DEFAULT_TARGET,
            allow_alt_pronunciations=allow_alt_pronunciations,
        )
        if strict_575_only and not check.is_strict_575:
            stats.dropped_non_575 += 1
            continue
        if max_oov_words is not None and len(check.oov_words) > max_oov_words:
            stats.dropped_non_575 += 1
            continue

        # Step 5: Exact/normalized cross-source deduplication.
        key = canonical_dedup_key(check.lines)
        if not key or key in dedup:
            stats.dropped_duplicate += 1
            continue
        dedup.add(key)

        topic = extract_topic(row) if isinstance(row, dict) else None
        if not topic and infer_missing_topics:
            topic = infer_topic_keywords(check.lines)

        records.append(
            HaikuRecord(
                lines=(check.lines[0], check.lines[1], check.lines[2]),
                text="\n".join(check.lines),
                topic=topic,
                source=source_name,
                syllables=(check.line_counts[0], check.line_counts[1], check.line_counts[2]),
                is_strict_575=check.is_strict_575,
                oov_count=len(check.oov_words),
            )
        )
        stats.retained_count += 1

    return records, stats


def split_records(
    records: Sequence[HaikuRecord],
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
    seed: int = 42,
) -> tuple[list[HaikuRecord], list[HaikuRecord], list[HaikuRecord]]:
    """Deterministically split curated records into `(train, val, test)`.

    Uses an isolated `random.Random(seed)` instance so splitting never mutates
    Python's global RNG state.
    """
    r_train, r_val, r_test = ratios
    if abs((r_train + r_val + r_test) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    n_train = int(n * r_train)
    n_val = int(n * r_val)

    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    return train, val, test


def format_pretrain_sample(record: HaikuRecord, *, include_topic: bool = True) -> str:
    """Format a haiku for scratch SLM pretraining (Notebooks 01–02).

    When `include_topic=True` and `record.topic` is present, prepends
    `<|topic|> <topic>\\n` before `<|haiku|>\\n` so the SLM learns both
    topic-conditioned generation and (via topic dropout) unconditional decoding.
    """
    body = f"{HAIKU_BOS}\n{record.lines[0]}\n{record.lines[1]}\n{record.lines[2]}\n{HAIKU_EOS}"
    if include_topic and record.topic:
        clean_topic = " ".join(record.topic.strip().split())
        if clean_topic:
            return f"{TOPIC_TOKEN} {clean_topic}\n{body}"
    return body


def format_sft_pair(record: HaikuRecord, *, seed: int | None = None) -> dict[str, str]:
    """Convert a verified 5-7-5 `HaikuRecord` into an instruction/completion pair.

    When `record.topic` is present (e.g., from `statworx/haiku`'s `keywords`),
    we ask for a haiku *about* that topic using varied templates to avoid
    overfitting to a single rigid prompt phrasing.
    """
    if record.topic:
        templates = (
            "Write a strict 5-7-5 haiku about {topic}. Output only the three lines.",
            "Compose a 5-7-5 haiku inspired by {topic}.",
            "Create a three-line haiku (5-7-5 syllables) capturing {topic}.",
            "Write a haiku about {topic}. Reply with only the poem.",
        )
        idx = (seed if seed is not None else abs(hash(record.text))) % len(templates)
        prompt = templates[idx].format(topic=record.topic)
    else:
        prompt = "Write a strict 5-7-5 English haiku. Output only the three lines."

    return {"prompt": prompt, "completion": record.text}


def _open_hf_rows(dataset_name: str, *, streaming: bool) -> Iterable[dict[str, Any]]:
    """Open an HF dataset's `train` split, or chain all splits if named differently."""
    import itertools
    from datasets import load_dataset

    try:
        return load_dataset(dataset_name, split="train", streaming=streaming)
    except ValueError:
        ds_dict = load_dataset(dataset_name, streaming=streaming)
        if isinstance(ds_dict, dict):
            return itertools.chain.from_iterable(ds_dict.values())
        return ds_dict


def _make_cache_key(payload: dict[str, Any]) -> str:
    """Create a short, stable hash key for a dataset configuration."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _record_to_dict(rec: HaikuRecord) -> dict[str, Any]:
    return {
        "lines": list(rec.lines),
        "text": rec.text,
        "topic": rec.topic,
        "source": rec.source,
        "syllables": list(rec.syllables),
        "is_strict_575": rec.is_strict_575,
        "oov_count": rec.oov_count,
    }


def _record_from_dict(d: dict[str, Any]) -> HaikuRecord:
    return HaikuRecord(
        lines=tuple(d["lines"]),  # type: ignore[arg-type]
        text=d["text"],
        topic=d.get("topic"),
        source=d.get("source", "unknown"),
        syllables=tuple(d.get("syllables", DEFAULT_TARGET)),  # type: ignore[arg-type]
        is_strict_575=bool(d.get("is_strict_575", True)),
        oov_count=int(d.get("oov_count", 0)),
    )


def _stats_from_dict(d: dict[str, Any]) -> CurationStats:
    return CurationStats(
        raw_count=int(d.get("raw_count", 0)),
        dropped_empty_or_malformed=int(d.get("dropped_empty_or_malformed", 0)),
        dropped_profanity=int(d.get("dropped_profanity", 0)),
        dropped_noise=int(d.get("dropped_noise", 0)),
        dropped_line_count=int(d.get("dropped_line_count", 0)),
        dropped_non_575=int(d.get("dropped_non_575", 0)),
        dropped_duplicate=int(d.get("dropped_duplicate", 0)),
        retained_count=int(d.get("retained_count", 0)),
    )


def load_hf_pretrain_corpus(
    *,
    sources: Sequence[str] = ("statworx/haiku", "taucris/haiku_333K"),
    strict_575_only: bool = False,
    max_rows_per_source: int | None = None,
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
    seed: int = 42,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> tuple[list[HaikuRecord], list[HaikuRecord], list[HaikuRecord], dict[str, CurationStats]]:
    """Load, clean, deduplicate, and split the HF pretraining corpus.

    Args:
        sources: HF dataset IDs to merge. `statworx/haiku` goes first because
            it includes `keywords` metadata, so deduplication prefers its rows.
        strict_575_only: Keep `False` for scratch pretraining if you want more
            vocabulary diversity from `haiku_333K`, or `True` for strict 5-7-5
            pretraining (recommended ablation!).
        max_rows_per_source: Cap rows per source (e.g. `1500` when `SMOKE_TEST=True`).
        cache_dir: Optional persistent directory (e.g., Google Drive) where curated
            splits are saved as gzipped JSON so future sessions skip downloading.
        force_rebuild: If `True`, ignore any cached file and re-download/re-curate.
    """
    cache_path: Path | None = None
    if cache_dir is not None:
        key = _make_cache_key(
            {
                "sources": list(sources),
                "strict_575_only": strict_575_only,
            "format_version": "v2-topics",
                "max_rows_per_source": max_rows_per_source,
                "ratios": list(ratios),
                "seed": seed,
            }
        )
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        tag = "smoke" if max_rows_per_source is not None else "full"
        cache_path = cache_root / f"pretrain_{tag}_{key}.json.gz"

        if cache_path.exists() and not force_rebuild:
            print(f"[cache] Loading curated pretraining corpus from {cache_path}")
            with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            train = [_record_from_dict(r) for r in payload["train"]]
            val = [_record_from_dict(r) for r in payload["val"]]
            test = [_record_from_dict(r) for r in payload["test"]]
            stats = {k: _stats_from_dict(v) for k, v in payload["stats"].items()}
            for ds_name, st in stats.items():
                print(f"[{ds_name}] {st.summary()} (cached)")
            return train, val, test, stats

    seen_keys: set[str] = set()
    all_records: list[HaikuRecord] = []
    all_stats: dict[str, CurationStats] = {}

    for ds_name in sources:
        logger.info("Loading HF dataset: %s", ds_name)
        ds = _open_hf_rows(ds_name, streaming=(max_rows_per_source is not None))
        if max_rows_per_source is not None:
            raw_iter: Iterable[dict[str, Any]] = (
                row for _, row in zip(range(max_rows_per_source), ds, strict=False)
            )
        else:
            raw_iter = ds

        records, stats = curate_haiku_records(
            raw_iter,
            source_name=ds_name,
            strict_575_only=strict_575_only,
            seen_keys=seen_keys,
        )
        all_records.extend(records)
        all_stats[ds_name] = stats
        print(f"[{ds_name}] {stats.summary()}")

    if not all_records:
        raise RuntimeError(f"No valid haiku records retained from sources={sources}!")

    train, val, test = split_records(all_records, ratios=ratios, seed=seed)

    if cache_path is not None:
        payload = {
            "train": [_record_to_dict(r) for r in train],
            "val": [_record_to_dict(r) for r in val],
            "test": [_record_to_dict(r) for r in test],
            "stats": {k: asdict(v) for k, v in all_stats.items()},
        }
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        print(f"[cache] Saved curated pretraining corpus -> {cache_path}")

    return train, val, test, all_stats


def load_hf_sft_dataset(
    *,
    dataset_name: str = "statworx/haiku",
    max_rows: int | None = None,
    max_train_examples: int | None = None,
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
    seed: int = 42,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]], CurationStats]:
    """Load strictly verified 5-7-5 SFT prompt/completion pairs (optionally cached)."""
    cache_path: Path | None = None
    if cache_dir is not None:
        key = _make_cache_key(
            {
                "dataset_name": dataset_name,
                "max_rows": max_rows,
                "ratios": list(ratios),
                "seed": seed,
            }
        )
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        tag = "smoke" if max_rows is not None else "full"
        cache_path = cache_root / f"sft_{tag}_{key}.json.gz"

        # If a smaller smoke request runs and the full cache already exists, reuse it.
        if not cache_path.exists() and max_rows is not None and not force_rebuild:
            full_key = _make_cache_key(
                {
                    "dataset_name": dataset_name,
                    "max_rows": None,
                    "ratios": list(ratios),
                    "seed": seed,
                }
            )
            full_path = cache_root / f"sft_full_{full_key}.json.gz"
            if full_path.exists():
                cache_path = full_path

        if cache_path.exists() and not force_rebuild:
            print(f"[cache] Loading curated SFT dataset from {cache_path}")
            with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            train_pairs = list(payload["train"])
            val_pairs = list(payload["val"])
            stats = _stats_from_dict(payload["stats"])
            if max_train_examples is not None:
                train_pairs = train_pairs[:max_train_examples]
            print(f"[SFT {dataset_name}] {stats.summary()} (cached)")
            return train_pairs, val_pairs, stats

    ds = _open_hf_rows(dataset_name, streaming=(max_rows is not None))
    raw_iter: Iterable[dict[str, Any]] = (
        (row for _, row in zip(range(max_rows), ds, strict=False))
        if max_rows is not None
        else ds
    )
    records, stats = curate_haiku_records(
        raw_iter,
        source_name=dataset_name,
        strict_575_only=True,
        max_oov_words=0,  # SFT gold targets use 100% CMUdict-verified words.
    )
    print(f"[SFT {dataset_name}] {stats.summary()}")
    if not records:
        raise RuntimeError(f"No strict 5-7-5 SFT records retained from {dataset_name}!")

    train_rec, val_rec, _ = split_records(records, ratios=ratios, seed=seed)
    all_train_pairs = [format_sft_pair(r, seed=seed + i) for i, r in enumerate(train_rec)]
    val_pairs = [format_sft_pair(r, seed=seed + i) for i, r in enumerate(val_rec)]

    if cache_path is not None:
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump({"train": all_train_pairs, "val": val_pairs, "stats": asdict(stats)}, fh)
        print(f"[cache] Saved curated SFT dataset -> {cache_path}")

    train_pairs = all_train_pairs[:max_train_examples] if max_train_examples is not None else all_train_pairs
    return train_pairs, val_pairs, stats


def load_eval_prompts(
    dataset_name: str = "davanstrien/haiku_prompts",
    *,
    n: int = 200,
    seed: int = 42,
    allow_offline_fallback: bool = True,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> list[str]:
    """Load a deterministic held-out slice of `n` haiku topic prompts.

    Uses the `instructions` column of `davanstrien/haiku_prompts` (4,303 rows).
    Deduplicates and strips stray surrounding quotes seen in several rows.
    """
    cache_path: Path | None = None
    if cache_dir is not None:
        key = _make_cache_key({"dataset_name": dataset_name, "n": n, "seed": seed})
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"eval_prompts_{n}_{key}.json"
        if cache_path.exists() and not force_rebuild:
            print(f"[cache] Loading eval prompts from {cache_path}")
            return list(json.loads(cache_path.read_text(encoding="utf-8")))
        if not force_rebuild:
            for candidate in sorted(cache_root.glob("eval_prompts_*.json")):
                prompts = list(json.loads(candidate.read_text(encoding="utf-8")))
                if len(prompts) >= n:
                    print(f"[cache] Loading {n} eval prompts (sliced from {len(prompts)}) via {candidate}")
                    return prompts[:n]

    try:
        ds = _open_hf_rows(dataset_name, streaming=False)
        raw_prompts = []
        seen: set[str] = set()
        for row in ds:
            text = str(row.get("instructions") or row.get("prompt") or "").strip().strip('"').strip()
            # Drop obviously truncated synthetic rows (a few rows end mid-phrase).
            if len(text) < 20 or text.lower() in seen or is_profane(text):
                continue
            seen.add(text.lower())
            raw_prompts.append(text)

        rng = random.Random(seed)
        rng.shuffle(raw_prompts)
        selected = raw_prompts[:n]
        if cache_path is not None:
            cache_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
            print(f"[cache] Saved eval prompts -> {cache_path}")
        return selected
    except Exception as exc:
        if not allow_offline_fallback:
            raise
        logger.warning("Falling back to offline eval prompts (%s): %s", dataset_name, exc)
        # Ensure at least `n` unique prompts even when running completely offline.
        pool = list(OFFLINE_FALLBACK_PROMPTS)
        modifiers = ("at twilight", "in early spring", "after midnight", "in quiet mist", "under starlight")
        i = 0
        while len(pool) < n:
            base = OFFLINE_FALLBACK_PROMPTS[i % len(OFFLINE_FALLBACK_PROMPTS)].rstrip(".")
            mod = modifiers[(i // len(OFFLINE_FALLBACK_PROMPTS)) % len(modifiers)]
            pool.append(f"{base} {mod} (#{i + 1}).")
            i += 1
        return pool[:n]


def load_cached_eval_prompts(
    cache_dir: str | Path,
    *,
    dataset_name: str = "davanstrien/haiku_prompts",
    n: int = 200,
    seed: int = 42,
) -> list[str]:
    """Load cached held-out eval prompts created by `00_prepare_data.ipynb`.

    If an exact `n`-prompt cache file does not exist (e.g., running a
    `SMOKE_TEST` with `n=10` after NB00 cached `n=200`), slices the first `n`
    prompts from a larger cached file for the same `(dataset_name, seed)`.
    """
    cache_root = Path(cache_dir)
    key = _make_cache_key({"dataset_name": dataset_name, "n": n, "seed": seed})
    exact_path = cache_root / f"eval_prompts_{n}_{key}.json"
    if exact_path.exists():
        print(f"[cache] Loaded {n} eval prompts from {exact_path}")
        return list(json.loads(exact_path.read_text(encoding="utf-8")))

    # Fallback: reuse any larger cached prompt set (e.g. 200) for smaller slices (e.g. 10).
    for candidate in sorted(cache_root.glob("eval_prompts_*.json")):
        prompts = list(json.loads(candidate.read_text(encoding="utf-8")))
        if len(prompts) >= n:
            print(f"[cache] Loaded {n} eval prompts (sliced from {len(prompts)}) via {candidate}")
            return prompts[:n]

    raise FileNotFoundError(
        f"No cached eval prompts found in {cache_root}. "
        "Please run notebooks/00_prepare_data.ipynb first."
    )


def load_cached_pretrain_corpus(
    cache_dir: str | Path,
    *,
    sources: Sequence[str] = ("statworx/haiku", "taucris/haiku_333K"),
    strict_575_only: bool = False,
    max_rows_per_source: int | None = None,
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
    seed: int = 42,
) -> tuple[list[HaikuRecord], list[HaikuRecord], list[HaikuRecord], dict[str, CurationStats]]:
    """Load curated pretraining splits prepared by `00_prepare_data.ipynb`.

    If running a `SMOKE_TEST` (`max_rows_per_source` is set) and only the full
    cache exists, slices the cached full splits so you don't need to build two
    separate caches.
    """
    cache_root = Path(cache_dir)
    key = _make_cache_key(
        {
            "sources": list(sources),
            "strict_575_only": strict_575_only,
            "format_version": "v2-topics",
            "max_rows_per_source": max_rows_per_source,
            "ratios": list(ratios),
            "seed": seed,
        }
    )
    tag = "smoke" if max_rows_per_source is not None else "full"
    cache_path = cache_root / f"pretrain_{tag}_{key}.json.gz"

    if not cache_path.exists() and max_rows_per_source is not None:
        full_key = _make_cache_key(
            {
                "sources": list(sources),
                "strict_575_only": strict_575_only,
            "format_version": "v2-topics",
                "max_rows_per_source": None,
                "ratios": list(ratios),
                "seed": seed,
            }
        )
        full_path = cache_root / f"pretrain_full_{full_key}.json.gz"
        if full_path.exists():
            cache_path = full_path

    if not cache_path.exists():
        existing = sorted(p.name for p in cache_root.glob("pretrain_*.json.gz"))
        hint = (
            f"\nFound other cache file(s) in {cache_root}: {existing} "
            "(likely an older v1 cache without v2-topics or a SMOKE_TEST cache)."
            if existing
            else ""
        )
        raise FileNotFoundError(
            f"Cached pretraining corpus not found: {cache_path}{hint}\n"
            "Please run notebooks/00_prepare_data.ipynb (with SMOKE_TEST=False) first to prepare & cache the data."
        )

    print(f"[cache] Loading curated pretraining corpus from {cache_path}")
    with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train = [_record_from_dict(r) for r in payload["train"]]
    val = [_record_from_dict(r) for r in payload["val"]]
    test = [_record_from_dict(r) for r in payload["test"]]
    stats = {k: _stats_from_dict(v) for k, v in payload["stats"].items()}
    if max_rows_per_source is not None and cache_path.name.startswith("pretrain_full_"):
        train = train[:max_rows_per_source]
        val = val[: max(1, max_rows_per_source // 10)]
        test = test[: max(1, max_rows_per_source // 10)]
        print(f"[cache] Sliced full cache for SMOKE_TEST -> train={len(train)}, val={len(val)}, test={len(test)}")
    for ds_name, st in stats.items():
        print(f"[{ds_name}] {st.summary()} (cached)")
    return train, val, test, stats


def load_hf_dpo_dataset(
    dataset_name: str = "davanstrien/haiku_dpo",
    *,
    min_score_gap: int = 2,
    verify_chosen_575: bool = True,
    max_examples: int | None = None,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Load & re-audit `davanstrien/haiku_dpo` pairs for optional DPO comparison.

    Why re-audit?
        `davanstrien/haiku_dpo` was scored with a different rule-based counter.
        Re-verifying `chosen` with our exact `validate_haiku` guarantees apples-
        to-apples alignment against the same oracle used by GRPO and `eval.py`.
    """
    cache_path: Path | None = None
    if cache_dir is not None:
        key = _make_cache_key(
            {
                "dataset_name": dataset_name,
                "min_score_gap": min_score_gap,
                "verify_chosen_575": verify_chosen_575,
                "seed": seed,
            }
        )
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"dpo_{key}.json.gz"
        if cache_path.exists() and not force_rebuild:
            print(f"[cache] Loading audited DPO dataset from {cache_path}")
            with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            pairs = list(payload["pairs"])
            counts = dict(payload["counts"])
            if max_examples is not None:
                pairs = pairs[:max_examples]
            return pairs, counts

    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    pairs: list[dict[str, str]] = []
    counts = {"raw": 0, "dropped_gap": 0, "dropped_profanity": 0, "dropped_chosen_not_575": 0, "retained": 0}

    for row in ds:
        counts["raw"] += 1
        gap = int(row.get("difference_in_score", 0) or 0)
        if gap < min_score_gap:
            counts["dropped_gap"] += 1
            continue

        prompt = str(row.get("question", "")).strip()
        chosen = str(row.get("chosen", "")).strip()
        rejected = str(row.get("rejected", "")).strip()
        if not (prompt and chosen and rejected) or chosen == rejected:
            counts["dropped_gap"] += 1
            continue
        if is_profane(prompt) or is_profane(chosen) or is_profane(rejected):
            counts["dropped_profanity"] += 1
            continue

        chosen_check = validate_haiku(chosen)
        if verify_chosen_575 and not chosen_check.is_strict_575:
            counts["dropped_chosen_not_575"] += 1
            continue

        pairs.append({"prompt": prompt, "chosen": "\n".join(chosen_check.lines), "rejected": rejected})
        counts["retained"] += 1

    rng = random.Random(seed)
    rng.shuffle(pairs)
    if cache_path is not None:
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump({"pairs": pairs, "counts": counts}, fh)
        print(f"[cache] Saved audited DPO dataset -> {cache_path}")
    if max_examples is not None:
        pairs = pairs[:max_examples]
    return pairs, counts
