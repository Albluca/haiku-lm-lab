"""CPU unit tests for `haiku_lab.run_io` (logging, state, resume, HF ckpt discovery, GPU probe)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from haiku_lab.run_io import (
    RunLogger,
    describe_gpu,
    find_latest_hf_checkpoint,
    load_training_state,
    mark_stage_complete,
    reset_training_state,
    save_training_state,
    should_skip_stage,
)


def test_run_logger_writes_external_files(tmp_path: Path):
    logger = RunLogger(tmp_path, notebook="nb_test", resume_mode="auto", run_id="r1")
    logger.section("Stage: train")
    logger.log("hello world")
    logger.append_history({"stage": "train", "epoch": 1, "val_loss": 1.23})
    logger.append_history({"stage": "train", "epoch": 2, "val_loss": 0.98})

    md_path, jsonl_path = logger.write_samples(
        [
            {"prompt": "autumn", "text": "a\nb\nc", "syllables": [5, 7, 5], "passed": True, "topic_adherence": 0.75},
            {"prompt": "snow", "text": "d\ne\nf", "syllables": [4, 7, 5], "passed": False},
        ],
        title="Test Samples",
    )
    summary_path = logger.write_summary("Test Summary", [("Metrics", "- val_loss: `0.98`")])

    log_txt = logger.log_path.read_text(encoding="utf-8")
    assert "SESSION START | notebook=nb_test" in log_txt
    assert "--- Stage: train ---" in log_txt
    assert "hello world" in log_txt

    hist_rows = [json.loads(ln) for ln in logger.history_path.read_text(encoding="utf-8").splitlines()]
    assert len(hist_rows) == 2
    assert hist_rows[1]["epoch"] == 2
    assert "ts" in hist_rows[0]

    assert md_path.exists() and "PASS 5-7-5" in md_path.read_text(encoding="utf-8")
    assert "topic=0.750" in md_path.read_text(encoding="utf-8")
    jsonl_rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(jsonl_rows) == 2 and jsonl_rows[0]["passed"] is True
    assert summary_path.exists() and "## Metrics" in summary_path.read_text(encoding="utf-8")


def test_training_state_atomic_and_stage_skipping(tmp_path: Path):
    state = load_training_state(tmp_path)
    assert state["epochs_completed"] == 0
    assert should_skip_stage(state, "train", "auto") is False

    artifact = tmp_path / "model.weights.h5"
    artifact.write_bytes(b"weights")
    state["epochs_completed"] = 3
    mark_stage_complete(tmp_path, state, "train", artifacts=[artifact], metadata={"best_val_loss": 1.1})

    reloaded = load_training_state(tmp_path)
    assert reloaded["epochs_completed"] == 3
    assert reloaded["completed_stages"]["train"]["metadata"]["best_val_loss"] == 1.1
    assert should_skip_stage(reloaded, "train", "auto", required_paths=[artifact]) is True
    assert should_skip_stage(reloaded, "train", "fresh", required_paths=[artifact]) is False

    # Missing or empty required artifact forces rerun even in "auto" mode.
    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    assert should_skip_stage(reloaded, "train", "auto", required_paths=[tmp_path / "missing.bin"]) is False
    assert should_skip_stage(reloaded, "train", "auto", required_paths=[empty_file]) is False

    reset = reset_training_state(tmp_path, remove_files=[artifact])
    assert reset["epochs_completed"] == 0
    assert reset["completed_stages"] == {}
    assert not artifact.exists()


def test_find_latest_hf_checkpoint(tmp_path: Path):
    assert find_latest_hf_checkpoint(tmp_path / "nonexistent") is None
    assert find_latest_hf_checkpoint(tmp_path) is None

    for name in ("checkpoint-9", "checkpoint-25", "checkpoint-100", "not-a-checkpoint"):
        d = tmp_path / name
        d.mkdir()
        (d / "trainer_state.json").write_text("{}", encoding="utf-8")

    # Empty checkpoint dir should be ignored even if numeric step is higher.
    (tmp_path / "checkpoint-200").mkdir()

    latest = find_latest_hf_checkpoint(tmp_path)
    assert latest == str(tmp_path / "checkpoint-100")


def test_describe_gpu_schema():
    info = describe_gpu()
    assert set(info.keys()) == {"available", "name", "vram_gb", "compute_cap", "is_ampere_plus"}
    assert isinstance(info["available"], bool)
    assert isinstance(info["name"], str)
    assert isinstance(info["vram_gb"], float)
    assert isinstance(info["is_ampere_plus"], bool)


def test_keras_full_state_disconnect_and_resume(tmp_path: Path):
    keras = pytest.importorskip("keras")
    from haiku_lab.models_keras import SLMConfig, build_keras_slm
    from haiku_lab.run_io import restore_keras_checkpoint, save_keras_checkpoint

    cfg = SLMConfig(vocab_size=64, seq_len=8, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, ffn_hidden=64, dropout=0.0)
    rng = np.random.default_rng(7)
    x = rng.integers(0, cfg.vocab_size, size=(8, cfg.seq_len), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(8, cfg.seq_len), dtype=np.int32)

    def _make_compiled():
        m = build_keras_slm(cfg)
        sched = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=20, alpha=0.1)
        opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=0.05)
        m.compile(optimizer=opt, loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        return m, opt

    # Session 1: train epoch 1 and save full checkpoint.
    keras.utils.set_random_seed(42)
    m1, opt1 = _make_compiled()
    h1 = m1.fit(x, y, batch_size=4, epochs=1, verbose=0)
    best_path = tmp_path / "best.weights.h5"
    state1 = load_training_state(tmp_path)
    save_keras_checkpoint(
        m1, opt1, tmp_path, state1,
        epoch=1, val_loss=float(h1.history["loss"][-1]),
        best_weights_path=best_path, is_best=True,
    )
    iter_after_ep1 = int(keras.ops.convert_to_numpy(opt1.iterations))
    saved_opt_vars = [np.asarray(keras.ops.convert_to_numpy(v)).copy() for v in opt1.variables]
    saved_weights = [np.asarray(keras.ops.convert_to_numpy(w)).copy() for w in m1.weights]
    assert iter_after_ep1 == 2

    # Session 2: brand-new model & optimizer restored from disk.
    keras.utils.set_random_seed(999)
    m2, opt2 = _make_compiled()
    w_ok, opt_ok, reason = restore_keras_checkpoint(m2, opt2, tmp_path, fallback_weights_path=best_path)
    assert w_ok and opt_ok, reason
    assert int(keras.ops.convert_to_numpy(opt2.iterations)) == iter_after_ep1

    for v_restored, v_saved in zip(opt2.variables, saved_opt_vars):
        assert np.allclose(np.asarray(keras.ops.convert_to_numpy(v_restored)), v_saved, atol=0.0)
    for w_restored, w_saved in zip(m2.weights, saved_weights):
        assert np.allclose(np.asarray(keras.ops.convert_to_numpy(w_restored)), w_saved, atol=0.0)

    # Continue epoch 2 and confirm optimizer step counter advances seamlessly.
    h2 = m2.fit(x, y, batch_size=4, epochs=1, verbose=0)
    assert np.isfinite(float(h2.history["loss"][-1]))
    assert int(keras.ops.convert_to_numpy(opt2.iterations)) == iter_after_ep1 + 2
