"""Disconnect-resilient checkpointing, state tracking, and external file logging.

All Google Colab notebooks in `haiku-lm-lab` use this module so that:
  1. Cell outputs stay concise (1-3 status lines + Drive file paths per cell),
     preventing Colab browser tab disconnects and bloated notebook JSON diffs.
  2. Full logs, epoch/step metrics, generated haiku samples, and Markdown
     summaries are flushed continuously to Google Drive (`RUN_DIR`).
  3. Any disconnected run resumes seamlessly via `RESUME_MODE = "auto"` from
     the last completed epoch/step and skips already-finished stages whose
     required artifacts exist on disk.

Note: Zero heavy ML frameworks are imported at module top level so lightweight
environments (e.g. Gradio demo or CPU-only utility scripts) can safely import
`RunLogger`, `load_training_state`, `find_latest_hf_checkpoint`, etc.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


def utc_iso_now() -> str:
    """Return current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_log_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically using a sibling `.tmp` file + fsync + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _default_training_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "completed_stages": {},
        "epochs_completed": 0,
        "global_step": 0,
        "best_val_loss": None,
        "tokens_seen": 0,
        "updated_at": None,
        "extra": {},
    }


def load_training_state(run_dir: str | Path) -> dict[str, Any]:
    """Load `training_state.json` from `run_dir`, returning defaults if missing/empty."""
    state_path = Path(run_dir) / "training_state.json"
    if not state_path.exists():
        return _default_training_state()
    raw = state_path.read_text(encoding="utf-8").strip()
    if not raw:
        return _default_training_state()
    data = json.loads(raw)
    if not isinstance(data, dict):
        return _default_training_state()
    merged = _default_training_state()
    merged.update(data)
    if not isinstance(merged.get("completed_stages"), dict):
        merged["completed_stages"] = {}
    if not isinstance(merged.get("extra"), dict):
        merged["extra"] = {}
    return merged


def save_training_state(run_dir: str | Path, state: dict[str, Any]) -> Path:
    """Persist `state` atomically to `run_dir/training_state.json`."""
    state_path = Path(run_dir) / "training_state.json"
    state["updated_at"] = utc_iso_now()
    _atomic_write_text(state_path, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    return state_path


def reset_training_state(
    run_dir: str | Path,
    *,
    remove_files: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Remove persisted state, history, and specified checkpoint files/dirs for a fresh run."""
    run_path = Path(run_dir)
    targets = [
        run_path / "training_state.json",
        run_path / "history.jsonl",
        *(Path(p) for p in remove_files),
    ]
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists() or target.is_symlink():
            try:
                target.unlink()
            except FileNotFoundError:
                pass
    fresh = _default_training_state()
    save_training_state(run_path, fresh)
    return fresh


def mark_stage_complete(
    run_dir: str | Path,
    state: dict[str, Any],
    stage: str,
    artifacts: Sequence[str | Path] = (),
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record `stage` as completed in `state` and flush `training_state.json`."""
    completed = state.setdefault("completed_stages", {})
    completed[stage] = {
        "completed_at": utc_iso_now(),
        "artifacts": [str(a) for a in artifacts],
        "metadata": dict(metadata) if metadata else {},
    }
    save_training_state(run_dir, state)
    return state


def should_skip_stage(
    state: dict[str, Any],
    stage: str,
    resume_mode: str = "auto",
    required_paths: Sequence[str | Path] = (),
) -> bool:
    """Return True iff `resume_mode == 'auto'`, stage is marked done, and artifacts exist."""
    if resume_mode != "auto":
        return False
    if stage not in state.get("completed_stages", {}):
        return False
    for req in required_paths:
        p = Path(req)
        if not p.exists():
            return False
        if p.is_file() and p.stat().st_size == 0:
            return False
    return True


def _format_sample_markdown(idx: int, sample: dict[str, Any]) -> str:
    """Render one generated haiku record as a readable Markdown block."""
    prompt = str(sample.get("prompt") or sample.get("topic") or "unconditioned").strip()
    text = str(sample.get("text") or sample.get("completion") or "").strip()
    passed = sample.get("passed", sample.get("is_575"))
    badge = "PASS 5-7-5" if passed is True else ("FAIL" if passed is False else "UNCHECKED")
    counts = sample.get("syllables") or sample.get("syllable_counts")
    topic_score = sample.get("topic_adherence", sample.get("topic_score"))

    header_parts = [f"### Sample {idx} — `{prompt}`", f"[{badge}]"]
    if counts:
        header_parts.append(f"syllables={list(counts)}")
    if topic_score is not None:
        header_parts.append(f"topic={float(topic_score):.3f}")

    lines = [" | ".join(header_parts), "", "```text", text or "(empty)", "```"]
    return "\n".join(lines)


class RunLogger:
    """Append-only file logger and artifact writer for quiet Colab notebook runs."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        notebook: str = "",
        resume_mode: str = "auto",
        run_id: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.log_path = self.run_dir / "logs" / "run.log"
        self.history_path = self.run_dir / "history.jsonl"
        self.samples_md_path = self.run_dir / "samples.md"
        self.samples_jsonl_path = self.run_dir / "samples.jsonl"
        self.summary_path = self.run_dir / "summary.md"
        self.notebook = notebook
        self.resume_mode = resume_mode
        self.run_id = run_id or utc_iso_now()

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        banner = (
            f"=== SESSION START | notebook={self.notebook or 'unknown'} "
            f"| resume_mode={self.resume_mode} | run_id={self.run_id} ==="
        )
        self.log(banner, echo=False)

    def log(self, msg: str, *, echo: bool = False) -> None:
        """Append a timestamped line to `logs/run.log` and flush immediately."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        text = str(msg).rstrip("\n")
        with open(self.log_path, "a", encoding="utf-8") as f:
            for line in text.splitlines() or [""]:
                f.write(f"[{_utc_log_ts()}] {line}\n")
            f.flush()
        if echo:
            print(text)

    def section(self, title: str) -> None:
        """Write a section header divider into `logs/run.log` (never prints to stdout)."""
        self.log(f"--- {title} ---", echo=False)

    def append_history(self, record: dict[str, Any]) -> Path:
        """Append one JSON metric record to `history.jsonl` and flush immediately."""
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(record)
        payload.setdefault("ts", utc_iso_now())
        line = json.dumps(payload, ensure_ascii=False)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
        return self.history_path

    def write_samples(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        title: str = "Generated Haiku Samples",
        append: bool = False,
        md_path: str | Path | None = None,
        jsonl_path: str | Path | None = None,
    ) -> tuple[Path, Path]:
        """Write generated haikus to Markdown and JSONL files under `run_dir`."""
        target_md = Path(md_path) if md_path is not None else self.samples_md_path
        target_jsonl = Path(jsonl_path) if jsonl_path is not None else self.samples_jsonl_path
        target_md.parent.mkdir(parents=True, exist_ok=True)
        target_jsonl.parent.mkdir(parents=True, exist_ok=True)

        jsonl_lines = [json.dumps(dict(s), ensure_ascii=False) for s in samples]
        md_blocks = [_format_sample_markdown(i + 1, s) for i, s in enumerate(samples)]

        if append and target_jsonl.exists():
            with open(target_jsonl, "a", encoding="utf-8") as f:
                for line in jsonl_lines:
                    f.write(line + "\n")
                f.flush()
        else:
            _atomic_write_text(target_jsonl, ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "")

        if append and target_md.exists():
            with open(target_md, "a", encoding="utf-8") as f:
                f.write(f"\n## {title} ({_utc_log_ts()})\n\n")
                f.write("\n\n".join(md_blocks) + "\n")
                f.flush()
        else:
            header = f"# {title}\n\nUpdated: `{_utc_log_ts()}` | Samples: `{len(samples)}`\n\n"
            body = "\n\n".join(md_blocks) if md_blocks else "_No samples recorded._"
            _atomic_write_text(target_md, header + body + "\n")

        return target_md, target_jsonl

    def write_summary(
        self,
        title: str,
        sections: Sequence[tuple[str, str]],
        *,
        path: str | Path | None = None,
    ) -> Path:
        """Atomically write a concise Markdown summary report to `summary.md`."""
        target = Path(path) if path is not None else self.summary_path
        parts = [f"# {title}", "", f"Updated: `{_utc_log_ts()}` | Run Dir: `{self.run_dir}`", ""]
        for heading, body in sections:
            parts.append(f"## {heading}")
            parts.append("")
            parts.append(body.rstrip())
            parts.append("")
        _atomic_write_text(target, "\n".join(parts))
        return target


def save_keras_checkpoint(
    model: Any,
    optimizer: Any,
    run_dir: str | Path,
    state: dict[str, Any],
    *,
    epoch: int,
    val_loss: float,
    best_weights_path: str | Path | None = None,
    latest_weights_name: str = "latest.weights.h5",
    latest_opt_name: str = "latest_optimizer.npz",
    is_best: bool = False,
) -> dict[str, Any]:
    """Save full Keras 3 training state (latest weights, optimizer arrays, optional best, state JSON)."""
    import keras
    import numpy as np

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    # Save latest model weights (overwritten each epoch).
    latest_w_path = run_path / latest_weights_name
    tmp_w_path = run_path / (latest_weights_name + ".tmp.weights.h5")
    model.save_weights(str(tmp_w_path))
    os.replace(tmp_w_path, latest_w_path)

    # Save optimizer variables atomically using an open binary handle so np.savez
    # does NOT append an extra `.npz` suffix to the temp filename.
    opt_arrays = {
        f"v{i}": np.asarray(keras.ops.convert_to_numpy(v))
        for i, v in enumerate(optimizer.variables)
    }
    opt_path = run_path / latest_opt_name
    tmp_opt_path = run_path / (latest_opt_name + ".tmp")
    with open(tmp_opt_path, "wb") as f:
        np.savez(f, **opt_arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_opt_path, opt_path)

    if is_best and best_weights_path is not None:
        best_p = Path(best_weights_path)
        best_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_best = best_p.with_name(best_p.name + ".tmp.weights.h5")
        model.save_weights(str(tmp_best))
        os.replace(tmp_best, best_p)
        state["best_val_loss"] = float(val_loss)
    elif state.get("best_val_loss") is None:
        state["best_val_loss"] = float(val_loss)

    state["epochs_completed"] = int(epoch)
    iterations = getattr(optimizer, "iterations", None)
    if iterations is not None:
        state["global_step"] = int(keras.ops.convert_to_numpy(iterations))
    save_training_state(run_path, state)
    return state


def restore_keras_checkpoint(
    model: Any,
    optimizer: Any,
    run_dir: str | Path,
    *,
    latest_weights_name: str = "latest.weights.h5",
    latest_opt_name: str = "latest_optimizer.npz",
    fallback_weights_path: str | Path | None = None,
) -> tuple[bool, bool, str]:
    """Restore Keras 3 model weights + optimizer state if available.

    Returns `(weights_loaded, optimizer_restored, reason)`.
    """
    import numpy as np

    run_path = Path(run_dir)
    latest_w_path = run_path / latest_weights_name
    latest_opt_path = run_path / latest_opt_name

    if latest_w_path.exists():
        model.load_weights(str(latest_w_path))
        if latest_opt_path.exists():
            optimizer.build(model.trainable_variables)
            with np.load(latest_opt_path) as data:
                arrays = [data[f"v{i}"] for i in range(len(data.files))]
            opt_vars = list(optimizer.variables)
            if len(arrays) == len(opt_vars) and all(
                tuple(arr.shape) == tuple(v.shape) for arr, v in zip(arrays, opt_vars)
            ):
                for v, arr in zip(opt_vars, arrays):
                    v.assign(arr)
                return True, True, f"restored latest weights and {len(opt_vars)} optimizer vars"
            return (
                True,
                False,
                f"restored latest weights; optimizer state skipped (shape/count mismatch: "
                f"{len(arrays)} saved vs {len(opt_vars)} expected)",
            )
        return True, False, "restored latest weights (no optimizer file found)"

    if fallback_weights_path is not None and Path(fallback_weights_path).exists():
        model.load_weights(str(fallback_weights_path))
        return True, False, "loaded legacy best weights without optimizer state"

    return False, False, "no checkpoint found"


_HF_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_hf_checkpoint(output_dir: str | Path) -> str | None:
    """Return the path to the highest-step non-empty `checkpoint-<N>` dir, or None."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    best_step = -1
    best_path: Path | None = None
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _HF_CKPT_RE.match(entry.name)
        if not match:
            continue
        if not any(entry.iterdir()):
            continue
        step = int(match.group(1))
        if step > best_step:
            best_step = step
            best_path = entry
    return str(best_path) if best_path is not None else None


def describe_gpu() -> dict[str, Any]:
    """Query `nvidia-smi` for GPU name, VRAM (GB), and compute capability (safe on CPU)."""
    cpu_info: dict[str, Any] = {
        "available": False,
        "name": "CPU",
        "vram_gb": 0.0,
        "compute_cap": None,
        "is_ampere_plus": False,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return cpu_info
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0] if parts else "GPU"
        vram_mb = float(parts[1]) if len(parts) >= 2 else 0.0
        compute_cap: float | None = None
        if len(parts) >= 3:
            try:
                compute_cap = float(parts[2])
            except ValueError:
                compute_cap = None
        return {
            "available": True,
            "name": name,
            "vram_gb": round(vram_mb / 1024.0, 2),
            "compute_cap": compute_cap,
            "is_ampere_plus": (compute_cap is not None and compute_cap >= 8.0),
        }
    except Exception:
        return cpu_info
