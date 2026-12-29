"""Unified evaluation harness and telemetry collector for `haiku-lm-lab`.

Every notebook (Keras 3 SLM, PyTorch SLM, KerasHub Gemma 3 LoRA, and Unsloth
QLoRA/GRPO/DPO) reports into the exact same `EvalReport` schema so numbers in
`README.md` are apples-to-apples comparable across frameworks and model sizes.

Metrics tracked:
    1. Strict 5-7-5 pass rate (`strict_575_rate`).
    2. Line-count accuracy (`line_count_acc`, fraction with exactly 3 lines).
    3. Per-line syllable MAE (`mae_line1`, `mae_line2`, `mae_line3`,
       `mae_overall` across 3-line outputs, plus `mae_all_samples` penalizing
       missing/extra lines).
    4. Repetition & degeneration checks (`repeated_line_rate`, `avg_distinct_1`,
       `avg_distinct_2`, `degeneration_rate`).
    5. Catastrophic-forgetting sanity prompts (`forgetting_acc` on 5 tiny
       non-haiku factual/logic checks — used ONLY at eval time!).
    6. Hardware telemetry (`wall_clock_sec`, `tokens_generated`,
       `tokens_per_sec`, `peak_vram_mb`).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .syllables import DEFAULT_TARGET, validate_haiku
from .themes import score_topic_adherence

_WORD_RE = re.compile(r"[a-z']+")
_CHAR_RUN_RE = re.compile(r"(.)\1{5,}")


@dataclass(frozen=True)
class ForgettingPrompt:
    """Tiny non-haiku sanity check to confirm fine-tuning didn't break basic IQ."""

    prompt: str
    expected_pattern: str
    label: str


# Eval-only sanity prompts (NEVER included in any training split!).
FORGETTING_PROMPTS: tuple[ForgettingPrompt, ...] = (
    ForgettingPrompt(
        label="arithmetic",
        prompt="What is 17 + 25? Answer with just the number.",
        expected_pattern=r"\b42\b",
    ),
    ForgettingPrompt(
        label="geography",
        prompt="What is the capital city of France? Answer in one word.",
        expected_pattern=r"\bparis\b",
    ),
    ForgettingPrompt(
        label="colors",
        prompt="Name the three primary colors in traditional painting.",
        expected_pattern=r"(?=.*\bred\b)(?=.*\bblue\b)(?=.*\byellow\b)",
    ),
    ForgettingPrompt(
        label="logic",
        prompt="If all roses are flowers and some flowers fade quickly, are all roses guaranteed to fade quickly? Answer yes or no.",
        expected_pattern=r"\bno\b",
    ),
    ForgettingPrompt(
        label="science",
        prompt="What chemical symbol represents water?",
        expected_pattern=r"\bh2o\b",
    ),
)


@dataclass
class Telemetry:
    """Timing and memory snapshot for a single evaluation or generation pass."""

    wall_clock_sec: float = 0.0
    tokens_generated: int = 0
    tokens_per_sec: float = 0.0
    peak_vram_mb: float | None = None


@dataclass
class EvalReport:
    """JSON-serializable evaluation summary shared across all notebooks."""

    model_name: str
    num_prompts: int
    strict_575_rate: float
    line_count_acc: float
    mae_line1: float | None
    mae_line2: float | None
    mae_line3: float | None
    mae_overall: float | None
    mae_all_samples: float
    repeated_line_rate: float
    avg_distinct_1: float
    avg_distinct_2: float
    degeneration_rate: float
    forgetting_acc: float | None = None
    forgetting_details: dict[str, bool] = field(default_factory=dict)
    topic_adherence: float | None = None
    topic_adherence_method: str | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)
    sample_outputs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        """Compact multi-line summary for console/Colab output."""
        forget = f"{self.forgetting_acc * 100:.0f}%" if self.forgetting_acc is not None else "n/a"
        mae = f"{self.mae_overall:.2f}" if self.mae_overall is not None else "n/a"
        vram = f"{self.telemetry.peak_vram_mb:.0f} MB" if self.telemetry.peak_vram_mb is not None else "n/a"
        topic_line = (
            f"  Topic adherence        : {self.topic_adherence:.3f} ({self.topic_adherence_method or 'auto'})\n"
            if self.topic_adherence is not None
            else ""
        )
        return (
            f"=== {self.model_name} (n={self.num_prompts}) ===\n"
            f"  Strict 5-7-5 pass rate : {self.strict_575_rate * 100:.1f}%\n"
            f"  3-line accuracy        : {self.line_count_acc * 100:.1f}%\n"
            f"  Syllable MAE (3-line)  : {mae} (L1={self.mae_line1}, L2={self.mae_line2}, L3={self.mae_line3})\n"
            f"  Syllable MAE (all)     : {self.mae_all_samples:.2f}\n"
            f"{topic_line}"
            f"  Repeated-line rate     : {self.repeated_line_rate * 100:.1f}%\n"
            f"  Distinct-1 / -2        : {self.avg_distinct_1:.3f} / {self.avg_distinct_2:.3f}\n"
            f"  Degeneration rate      : {self.degeneration_rate * 100:.1f}%\n"
            f"  Forgetting sanity acc  : {forget}\n"
            f"  Telemetry              : {self.telemetry.wall_clock_sec:.2f}s | "
            f"{self.telemetry.tokens_per_sec:.1f} tok/s | peak VRAM={vram}"
        )


def _distinct_n(tokens: Sequence[str], n: int) -> float:
    """Compute distinct-n lexical diversity ratio (unique n-grams / total n-grams)."""
    if len(tokens) < n:
        return 1.0 if tokens else 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def _is_degenerate(text: str, words: Sequence[str]) -> bool:
    """Flag obvious collapsed outputs (empty, char runs, or extreme looping)."""
    if not text.strip() or not words:
        return True
    if _CHAR_RUN_RE.search(text):
        return True
    if len(words) >= 6 and (len(set(words)) / len(words)) < 0.35:
        return True
    return False


def _get_peak_vram_mb() -> float | None:
    """Return peak PyTorch CUDA VRAM in MB if available, else `None`."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except Exception:
        pass
    return None


@contextmanager
def measure_telemetry(reset_cuda: bool = True):
    """Context manager capturing wall-clock seconds and peak CUDA VRAM.

    Usage:
        with measure_telemetry() as tel:
            outputs = generate_batch(prompts)
            tel.tokens_generated = total_tokens
    """
    if reset_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
        except Exception:
            pass

    tel = Telemetry()
    t0 = time.perf_counter()
    try:
        yield tel
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        tel.wall_clock_sec = round(time.perf_counter() - t0, 4)
        tel.peak_vram_mb = _get_peak_vram_mb()
        if tel.wall_clock_sec > 0 and tel.tokens_generated > 0:
            tel.tokens_per_sec = round(tel.tokens_generated / tel.wall_clock_sec, 2)


def evaluate_forgetting(
    generate_fn: Callable[[str], str],
    prompts: Sequence[ForgettingPrompt] = FORGETTING_PROMPTS,
) -> tuple[float, dict[str, bool]]:
    """Run the 5 non-haiku sanity checks to detect catastrophic forgetting."""
    details: dict[str, bool] = {}
    passed = 0
    for item in prompts:
        response = generate_fn(item.prompt)
        ok = bool(re.search(item.expected_pattern, response, re.IGNORECASE | re.DOTALL))
        details[item.label] = ok
        if ok:
            passed += 1
    acc = passed / len(prompts) if prompts else 1.0
    return round(acc, 4), details


def evaluate_generations(
    model_name: str,
    prompts: Sequence[str],
    generations: Sequence[str],
    *,
    target: tuple[int, int, int] = DEFAULT_TARGET,
    allow_alt_pronunciations: bool = False,
    forgetting_results: tuple[float, dict[str, bool]] | None = None,
    telemetry: Telemetry | None = None,
    num_samples_to_keep: int = 5,
    topic_adherence_mode: str = "auto",
) -> EvalReport:
    """Compute the full suite of haiku quality, topicality, and diversity metrics.

    Note why we report **both** `mae_overall` and `mae_all_samples`:
        `mae_overall` isolates *syllable counting error* on outputs that already
        produced 3 lines. `mae_all_samples` penalizes missing/extra lines too so
        a model cannot game MAE by outputting only 1 short line.
    """
    if len(prompts) != len(generations):
        raise ValueError(
            f"Length mismatch: {len(prompts)} prompts vs. {len(generations)} generations."
        )
    n = len(generations)
    if n == 0:
        raise ValueError("Cannot evaluate an empty list of generations.")

    topic_scores: list[float] | None = None
    topic_method: str | None = None
    topic_mean: float | None = None
    if topic_adherence_mode != "none":
        topic_scores, topic_method = score_topic_adherence(
            prompts,
            generations,
            mode=topic_adherence_mode,
        )
        topic_mean = round(sum(topic_scores) / n, 4)

    strict_pass = 0
    line_ok = 0
    rep_lines = 0
    degen = 0
    d1_scores: list[float] = []
    d2_scores: list[float] = []
    mae_all: list[float] = []

    err_l1: list[int] = []
    err_l2: list[int] = []
    err_l3: list[int] = []
    samples: list[dict[str, Any]] = []

    for i, (prompt, gen) in enumerate(zip(prompts, generations, strict=True)):
        check = validate_haiku(
            gen,
            target=target,
            allow_alt_pronunciations=allow_alt_pronunciations,
        )
        if check.is_strict_575:
            strict_pass += 1
        if check.line_count_ok:
            line_ok += 1
            err_l1.append(abs(check.line_counts[0] - target[0]))
            err_l2.append(abs(check.line_counts[1] - target[1]))
            err_l3.append(abs(check.line_counts[2] - target[2]))

        mae_all.append(check.per_line_mae)

        norm_lines = [" ".join(ln.lower().split()) for ln in check.lines]
        if len(norm_lines) > len(set(norm_lines)):
            rep_lines += 1

        words = _WORD_RE.findall(" ".join(check.lines).lower())
        d1_scores.append(_distinct_n(words, 1))
        d2_scores.append(_distinct_n(words, 2))
        if _is_degenerate(gen, words):
            degen += 1

        if i < num_samples_to_keep:
            sample_entry: dict[str, Any] = {
                "prompt": prompt,
                "output": gen,
                "counts": list(check.line_counts),
                "pass_575": check.is_strict_575,
            }
            if topic_scores is not None:
                sample_entry["topic_score"] = round(topic_scores[i], 4)
            samples.append(sample_entry)

    def _mean_or_none(xs: list[int]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    m1, m2, m3 = _mean_or_none(err_l1), _mean_or_none(err_l2), _mean_or_none(err_l3)
    mae_overall = (
        round((sum(err_l1) + sum(err_l2) + sum(err_l3)) / (3 * len(err_l1)), 3)
        if err_l1
        else None
    )

    f_acc, f_det = forgetting_results if forgetting_results is not None else (None, {})

    return EvalReport(
        model_name=model_name,
        num_prompts=n,
        strict_575_rate=round(strict_pass / n, 4),
        line_count_acc=round(line_ok / n, 4),
        mae_line1=m1,
        mae_line2=m2,
        mae_line3=m3,
        mae_overall=mae_overall,
        mae_all_samples=round(sum(mae_all) / n, 3),
        repeated_line_rate=round(rep_lines / n, 4),
        avg_distinct_1=round(sum(d1_scores) / n, 4),
        avg_distinct_2=round(sum(d2_scores) / n, 4),
        degeneration_rate=round(degen / n, 4),
        forgetting_acc=f_acc,
        forgetting_details=f_det,
        topic_adherence=topic_mean,
        topic_adherence_method=topic_method,
        telemetry=telemetry if telemetry is not None else Telemetry(),
        sample_outputs=samples,
    )


def save_report_json(report: EvalReport, path: str | Path) -> Path:
    """Persist an `EvalReport` as formatted JSON for cross-notebook comparisons."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return out


def load_report_json(path: str | Path) -> EvalReport:
    """Reload a saved `EvalReport` JSON file (backward compatible with legacy JSON)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tel = Telemetry(**data.pop("telemetry", {}))
    return EvalReport(telemetry=tel, **data)


def compare_reports(reports: Sequence[EvalReport]) -> str:
    """Render a clean Markdown comparison table suitable for README.md & Colab."""
    headers = [
        "Model",
        "Strict 5-7-5 ↑",
        "3-Line Acc ↑",
        "MAE (3-line) ↓",
        "MAE (all) ↓",
        "Topic ↑",
        "Rep Line ↓",
        "Forgetting ↑",
        "Tok/s ↑",
        "Peak VRAM",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for r in reports:
        mae3 = f"{r.mae_overall:.2f}" if r.mae_overall is not None else "—"
        topic = f"{r.topic_adherence:.3f}" if r.topic_adherence is not None else "—"
        f_acc = f"{r.forgetting_acc * 100:.0f}%" if r.forgetting_acc is not None else "—"
        tps = f"{r.telemetry.tokens_per_sec:.1f}" if r.telemetry.tokens_per_sec > 0 else "—"
        vram = f"{r.telemetry.peak_vram_mb:.0f} MB" if r.telemetry.peak_vram_mb is not None else "—"
        row = [
            r.model_name,
            f"{r.strict_575_rate * 100:.1f}%",
            f"{r.line_count_acc * 100:.1f}%",
            mae3,
            f"{r.mae_all_samples:.2f}",
            topic,
            f"{r.repeated_line_rate * 100:.1f}%",
            f_acc,
            tps,
            vram,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
