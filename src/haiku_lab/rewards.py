"""Verifiable RL reward functions for GRPO (`trl.GRPOTrainer`).

Why haikus are ideal for RLVR (Reinforcement Learning with Verifiable Rewards):
    Unlike open-ended chat preferences that require a noisy LLM-as-a-judge,
    5-7-5 syllabic compliance has an exact, deterministic programmatic oracle
    (`haiku_lab.syllables.validate_haiku`). GRPO samples a *group* of `G`
    completions per prompt, computes their group-relative advantages
    `A_i = (r_i - mean(r)) / (std(r) + eps)`, and reinforces completions that
    score higher than their siblings.

Shaping philosophy (avoiding sparse zero-gradient plateaus):
    A purely binary `1.0 if strict_575 else 0.0` reward stalls early if the base
    model gets 0% strict pass rate (all siblings tie at 0 -> zero advantage!).
    Instead, we decompose the reward into four smooth, non-gameable signals:
      1. `reward_line_count`   ∈ `[ 0.0, 1.0]`  — learn 3-line structure first.
      2. `reward_syllables_575`∈ `[ 0.0, 2.0]`  — smooth distance + exact bonus.
      3. `reward_format`       ∈ `[ 0.0, 0.5]`  — penalize chatty filler/fences.
      4. `reward_no_repetition`∈ `[-0.5, 0.5]`  — block reward-hacking loops
                                                   like `"a a a a a"`.

TRL signature compatibility:
    Every function accepts `(completions, **kwargs)` and returns `list[float]`,
    supporting both plain strings (`list[str]`) and chat-message completions
    (`list[list[dict[str, str]]]`) produced by `GRPOTrainer` when given chat
    prompts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from .syllables import DEFAULT_TARGET, count_line_syllables, parse_haiku_lines, validate_haiku
from .themes import score_topic_adherence

# Detects common LLM chatty preambles/postambles that violate "haiku only".
_CHATTER_RE = re.compile(
    r"(?:here(?:'s| is)\s+(?:a|your)\s+haiku|sure[,!]|certainly[,!]|hope you enjoy|syllables?\s*[:(])",
    re.IGNORECASE,
)

# Detects degenerate character runs like "aaaaaa" or "........".
_CHAR_RUN_RE = re.compile(r"(.)\1{4,}")

# Extracts lowercase alphabetic words for lexical repetition checks.
_WORD_RE = re.compile(r"[a-z']+")

RewardFunc = Callable[..., list[float]]


def _completion_to_text(completion: Any) -> str:
    """Extract raw assistant text from either a plain string or TRL chat turn.

    TRL `GRPOTrainer` passes:
      - `list[str]` when prompts are plain strings.
      - `list[list[{"role": "assistant", "content": "..."}]]` when prompts are
        chat-message lists.
    Handling both avoids subtle notebook breakage when switching model templates.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def reward_line_count(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward outputting exactly 3 non-empty lines.

    Scale:
      - 3 lines -> `+1.00`
      - 2 or 4 lines -> `+0.25` (smooth gradient toward 3)
      - 1 or 5+ lines -> `0.00`
    """
    target_n = len(kwargs.get("target", DEFAULT_TARGET))
    scores: list[float] = []
    for comp in completions:
        lines = parse_haiku_lines(_completion_to_text(comp))
        n = len(lines)
        if n == target_n:
            scores.append(1.0)
        elif abs(n - target_n) == 1:
            scores.append(0.25)
        else:
            scores.append(0.0)
    return scores


def reward_syllables_575(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward exact 5-7-5 syllable counts with smooth partial credit.

    Scale (`[0.0, 2.0]`):
      - Exact 3 lines AND exact `(5, 7, 5)` -> **`2.00`** (big unmistakable peak).
      - Otherwise (even if line count is slightly off):
          * `+0.30` for each matching target line (up to `0.60` when not all 3 match).
          * `+0.80 * exp(-0.45 * mae)` for smooth proximity shaping (closer MAE
            always scores strictly higher, avoiding zero-variance GRPO groups).
          * Non-exact totals are capped at `1.40` so there is a clean `+0.60`
            margin separating *almost right* from *strictly exact*.
    """
    target: tuple[int, int, int] = tuple(kwargs.get("target", DEFAULT_TARGET))  # type: ignore[assignment]
    scores: list[float] = []

    for comp in completions:
        text = _completion_to_text(comp)
        check = validate_haiku(text, target=target)

        if check.is_strict_575:
            scores.append(2.0)
            continue

        if not check.lines:
            scores.append(0.0)
            continue

        # Partial credit per matched line (only counted when line index exists).
        matched_lines = sum(
            1
            for i, tgt in enumerate(target)
            if i < len(check.line_counts) and check.line_counts[i] == tgt
        )
        per_line_bonus = 0.30 * min(matched_lines, len(target) - 1)

        # Smooth exponential shaping from penalized per-line MAE (0 MAE -> 0.80).
        proximity = 0.80 * math.exp(-0.45 * check.per_line_mae)

        # Cap imperfect haikus strictly below 2.0 so exact 5-7-5 dominates.
        scores.append(round(min(1.40, per_line_bonus + proximity), 4))

    return scores


def reward_format(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Reward clean haiku-only formatting with no chatter, fences, or leakage.

    Scale (`[0.0, 0.5]`):
      - Starts at `0.50` for clean, concise 3-line text.
      - Deducts for:
          * markdown code fences (```)           : `-0.15`
          * conversational chatter / preamble    : `-0.25`
          * leaked special tokens (`<|haiku|>`)  : `-0.20`
          * overly long lines (> 60 chars)       : `-0.10`
          * empty output                         : returns `0.0`
    """
    scores: list[float] = []
    for comp in completions:
        raw = _completion_to_text(comp).strip()
        if not raw:
            scores.append(0.0)
            continue

        score = 0.50
        if "```" in raw:
            score -= 0.15
        if _CHATTER_RE.search(raw):
            score -= 0.25
        if "<|haiku|>" in raw or "<|end|>" in raw or "<|topic|>" in raw:
            score -= 0.20

        lines = parse_haiku_lines(raw)
        if any(len(line) > 60 for line in lines):
            score -= 0.10
        if not lines or any(count_line_syllables(ln)[0] == 0 for ln in lines):
            score = 0.0

        scores.append(round(max(0.0, score), 4))
    return scores


def reward_no_repetition(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Penalize degenerate repetition / reward-hacking (e.g., `"a a a a a"`).

    A classic RL failure mode for syllable counters is discovering trivial
    1-syllable filler words repeated 5 / 7 / 5 times to score `+2.0` on
    `reward_syllables_575`. This reward closes that loophole.

    Scale (`[-0.5, 0.5]`):
      - Unique lines & high distinct-word ratio -> up to `+0.50`.
      - Repeated full lines, immediate word stutters (`"the the"`), character
        runs (`"aaaaa"`), or very low unique-word ratio -> down to `-0.50`.
    """
    scores: list[float] = []
    for comp in completions:
        raw = _completion_to_text(comp)
        lines = parse_haiku_lines(raw)
        if not lines:
            scores.append(-0.5)
            continue

        words = _WORD_RE.findall(" ".join(lines).lower())
        if not words:
            scores.append(-0.5)
            continue

        # 1. Duplicate full lines (normalized lowercase).
        norm_lines = [" ".join(ln.lower().split()) for ln in lines]
        dup_lines = len(norm_lines) - len(set(norm_lines))

        # 2. Immediate adjacent word repetition (e.g., `"rain rain rain"`).
        adj_repeats = sum(1 for a, b in zip(words, words[1:], strict=False) if a == b)

        # 3. Lexical diversity (type-token ratio).
        distinct_ratio = len(set(words)) / len(words)

        # 4. Character-level stutter (e.g., `"zzzzz"`).
        has_char_run = bool(_CHAR_RUN_RE.search(raw))

        # Start neutral-positive and apply explicit penalties for each defect.
        score = 0.50
        score -= 0.40 * dup_lines
        score -= 0.20 * adj_repeats
        if has_char_run:
            score -= 0.40
        if distinct_ratio < 0.70:
            # Linearly penalize low lexical variety below 70% unique words.
            score -= (0.70 - distinct_ratio) * 1.5

        scores.append(round(max(-0.5, min(0.5, score)), 4))
    return scores


def _prompt_to_text(prompt: Any) -> str:
    """Extract user prompt text from either a plain string or TRL chat turn list."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        # Prefer the last user message when given a system + user chat conversation.
        for msg in reversed(prompt):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        if prompt:
            last = prompt[-1]
            if isinstance(last, dict):
                return str(last.get("content", ""))
            return str(last)
    if isinstance(prompt, dict):
        return str(prompt.get("content", ""))
    return str(prompt)


def reward_topic_adherence(
    completions: Sequence[Any],
    prompts: Sequence[Any] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Reward semantic/lexical fidelity to the requested prompt theme (`[0.0, 1.0]`).

    Anti-reward-hacking gate:
        Full credit (`1.0x`) requires outputting the exact target line count
        (default 3 lines). Outputs with wrong line counts (e.g., a 1-line dump
        of topic keywords) are scaled down to **`0.25x`** so structure and
        strict 5-7-5 compliance stay dominant.

    Uses `BAAI/bge-base-en-v1.5` when a GPU + `sentence-transformers` are
    available (`topic_mode="auto"`), falling back cleanly to the deterministic
    100-theme taxonomy/lexical scorer on CPU.
    """
    if prompts is None or len(prompts) != len(completions):
        return [0.0] * len(completions)

    target_n = len(kwargs.get("target", DEFAULT_TARGET))
    topic_mode = str(kwargs.get("topic_mode", "auto"))
    prompt_texts = [_prompt_to_text(p) for p in prompts]
    comp_texts = [_completion_to_text(c) for c in completions]

    raw_sims, _ = score_topic_adherence(prompt_texts, comp_texts, mode=topic_mode)
    scores: list[float] = []
    for text, sim in zip(comp_texts, raw_sims, strict=True):
        lines = parse_haiku_lines(text)
        if not lines:
            scores.append(0.0)
        elif len(lines) == target_n:
            scores.append(round(float(sim), 4))
        else:
            scores.append(round(float(0.25 * sim), 4))
    return scores


# Plug directly into `GRPOTrainer(..., reward_funcs=DEFAULT_REWARD_FUNCS)`.
# Total theoretical score range: [-0.5, +5.0] per completion.
DEFAULT_REWARD_FUNCS: list[RewardFunc] = [
    reward_line_count,
    reward_syllables_575,
    reward_format,
    reward_no_repetition,
    reward_topic_adherence,
]


def score_completion(
    completion: Any,
    target: tuple[int, int, int] = DEFAULT_TARGET,
    prompt: Any | None = None,
    *,
    topic_mode: str = "auto",
) -> dict[str, float]:
    """Compute all individual reward components plus total score for one output."""
    lc = reward_line_count([completion], target=target)[0]
    syl = reward_syllables_575([completion], target=target)[0]
    fmt = reward_format([completion])[0]
    norep = reward_no_repetition([completion])[0]
    topic = (
        reward_topic_adherence([completion], prompts=[prompt], target=target, topic_mode=topic_mode)[0]
        if prompt is not None
        else 0.0
    )
    return {
        "line_count": lc,
        "syllables_575": syl,
        "format": fmt,
        "no_repetition": norep,
        "topic_adherence": topic,
        "total": round(lc + syl + fmt + norep + topic, 4),
    }


def combine_rewards(
    completions: Sequence[Any],
    weights: dict[str, float] | None = None,
    target: tuple[int, int, int] = DEFAULT_TARGET,
    prompts: Sequence[Any] | None = None,
    topic_mode: str = "auto",
) -> list[float]:
    """Compute a weighted scalar reward across all five verifiable components."""
    w = weights or {
        "line_count": 1.0,
        "syllables_575": 1.0,
        "format": 1.0,
        "no_repetition": 1.0,
        "topic_adherence": 1.0,
    }
    lc = reward_line_count(completions, target=target)
    syl = reward_syllables_575(completions, target=target)
    fmt = reward_format(completions)
    norep = reward_no_repetition(completions)
    topic = reward_topic_adherence(completions, prompts=prompts, target=target, topic_mode=topic_mode)
    return [
        round(
            w.get("line_count", 1.0) * a
            + w.get("syllables_575", 1.0) * b
            + w.get("format", 1.0) * c
            + w.get("no_repetition", 1.0) * d
            + w.get("topic_adherence", 1.0) * e,
            4,
        )
        for a, b, c, d, e in zip(lc, syl, fmt, norep, topic, strict=True)
    ]
