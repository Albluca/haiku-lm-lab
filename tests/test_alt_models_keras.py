"""CPU unit tests for `models_mamba_keras.py` and `models_moe_keras.py`.

Runs on whichever `KERAS_BACKEND` is active (`jax` or `torch`), verifying:
  1. Exact parameter counts (and active-per-token parameter math for MoE).
  2. Output logit shapes `(batch, seq_len, vocab_size)`.
  3. Strict causal invariance (mutating future tokens never perturbs earlier logits).
  4. **Exact numerical parity** between Mamba sequence `ops.scan` forward
     pass and token-by-token O(1) recurrent `step()` decoding (plus exact greedy
     token-for-token parity against `generate_keras`).
  5. MoE auxiliary load-balancing loss fires ONLY when `training=True`, keeping
     `val_loss` pure cross-entropy, and `inspect_routing` produces valid load
     fractions and normalized entropy in `[0, 1]`.
"""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from haiku_lab.models_keras import generate_keras  # noqa: E402
from haiku_lab.models_mamba_keras import (  # noqa: E402
    MambaConfig,
    MambaState,
    build_mamba_keras,
    count_parameters as count_mamba_params,
    generate_mamba_recurrent,
)
from haiku_lab.models_moe_keras import (  # noqa: E402
    MoEConfig,
    build_moe_keras,
    count_active_parameters,
    count_parameters as count_moe_params,
    inspect_routing,
)


def _trainable_count(model) -> int:
    return sum(int(np.prod(w.shape)) for w in model.trainable_weights)


def test_mamba_param_count_and_shapes():
    cfg = MambaConfig()
    model = build_mamba_keras(cfg)
    n_total = count_mamba_params(model)
    n_trainable = _trainable_count(model)

    assert 5_000_000 <= n_total <= 10_000_000
    assert n_total == 6_305_024
    assert n_trainable == 6_305_024

    x = np.random.default_rng(42).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    logits = keras.ops.convert_to_numpy(model(x, training=False))
    assert logits.shape == (2, 16, cfg.vocab_size)


def test_mamba_causal_invariance():
    keras.utils.set_random_seed(0)
    cfg = MambaConfig(d_model=64, n_layers=2, expand=2, d_state=8, d_conv=4, dt_rank=8, dropout=0.0, seq_len=32)
    model = build_mamba_keras(cfg)

    rng = np.random.default_rng(7)
    x1 = rng.integers(0, cfg.vocab_size, size=(1, 12), dtype=np.int32)
    x2 = x1.copy()
    x2[:, 6:] = (x2[:, 6:] + 13) % cfg.vocab_size

    l1 = keras.ops.convert_to_numpy(model(x1, training=False))
    l2 = keras.ops.convert_to_numpy(model(x2, training=False))
    assert np.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-5)


def test_mamba_parallel_vs_recurrent_state_parity():
    keras.utils.set_random_seed(123)
    cfg = MambaConfig(d_model=64, n_layers=3, expand=2, d_state=8, d_conv=4, dt_rank=8, dropout=0.0, seq_len=48)
    model = build_mamba_keras(cfg)

    seq = np.random.default_rng(99).integers(0, cfg.vocab_size, size=(2, 15), dtype=np.int32)
    logits_parallel = keras.ops.convert_to_numpy(model(seq, training=False))

    state = MambaState.zeros(batch_size=2, cfg=cfg)
    step_outputs = []
    for t in range(seq.shape[1]):
        l_t, state = model.step(seq[:, t], state)
        step_outputs.append(keras.ops.convert_to_numpy(l_t)[:, None, :])
    logits_recurrent = np.concatenate(step_outputs, axis=1)

    assert np.allclose(logits_parallel, logits_recurrent, atol=1e-4)

    # Exact greedy token-for-token parity against full-prefix `generate_keras`.
    prompt = [1, 12, 34, 56, 78]
    toks_full = generate_keras(model, prompt, max_new_tokens=16, temperature=0.0)
    toks_rec, elapsed = generate_mamba_recurrent(model, prompt, max_new_tokens=16, temperature=0.0)
    assert toks_full == toks_rec
    assert elapsed >= 0.0


def test_moe_param_counts_shapes_and_causal_invariance():
    cfg = MoEConfig()
    model = build_moe_keras(cfg)
    n_total = count_moe_params(model)
    n_trainable = _trainable_count(model)
    n_active = count_active_parameters(cfg)

    assert n_trainable == 19_288_320
    # Total includes 8 * 2 * 64 * 32 = 32,768 non-trainable RoPE buffer entries.
    assert n_total == 19_321_088
    assert 5_000_000 <= n_active <= 10_000_000
    assert n_active == 6_607_104

    rng = np.random.default_rng(11)
    x1 = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    logits = keras.ops.convert_to_numpy(model(x1, training=False))
    assert logits.shape == (2, 16, cfg.vocab_size)

    small_cfg = MoEConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, expert_hidden=64, dropout=0.0, seq_len=32,
    )
    small_model = build_moe_keras(small_cfg)
    x2 = x1[:, :12].copy()
    x3 = x2.copy()
    x3[:, 6:] = (x3[:, 6:] + 9) % small_cfg.vocab_size
    l2 = keras.ops.convert_to_numpy(small_model(x2, training=False))
    l3 = keras.ops.convert_to_numpy(small_model(x3, training=False))
    assert np.allclose(l2[:, :6, :], l3[:, :6, :], atol=1e-5)


def test_moe_aux_loss_only_during_training_and_routing_stats():
    keras.utils.set_random_seed(5)
    cfg = MoEConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, expert_hidden=64, aux_loss_coef=0.01, dropout=0.0, seq_len=32,
    )
    model = build_moe_keras(cfg)
    x = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(4, 10), dtype=np.int32)

    _ = model(x, training=False)
    assert len(model.losses) == 0

    _ = model(x, training=True)
    assert len(model.losses) == cfg.n_layers
    for loss_val in model.losses:
        v = float(keras.ops.convert_to_numpy(loss_val))
        assert v > 0.0 and np.isfinite(v)

    stats = inspect_routing(model, x)
    assert len(stats) == cfg.n_layers
    for entry in stats:
        assert abs(sum(entry["load_fractions"]) - 1.0) < 1e-3
        assert 0.0 <= entry["normalized_entropy"] <= 1.0001


def test_mamba_training_step_updates_ssm_params():
    """Ensure JAX gradient-checkpointed `ops.scan` trains cleanly and updates `A_log` & `D`."""
    keras.utils.set_random_seed(21)
    cfg = MambaConfig(
        vocab_size=64, seq_len=12, d_model=32, n_layers=2,
        expand=2, d_state=8, d_conv=4, dt_rank=8, dropout=0.0,
    )
    model = build_mamba_keras(cfg)
    a_before = np.asarray(keras.ops.convert_to_numpy(model.blocks[0].ssm.A_log)).copy()
    d_before = np.asarray(keras.ops.convert_to_numpy(model.blocks[0].ssm.D)).copy()

    rng = np.random.default_rng(21)
    x = rng.integers(0, cfg.vocab_size, size=(4, cfg.seq_len), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(4, cfg.seq_len), dtype=np.int32)

    opt = keras.optimizers.AdamW(learning_rate=1e-2, weight_decay=0.0)
    model.compile(optimizer=opt, loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    hist = model.fit(x, y, batch_size=2, epochs=1, verbose=0)
    loss_val = float(hist.history["loss"][-1])
    assert np.isfinite(loss_val)

    a_after = np.asarray(keras.ops.convert_to_numpy(model.blocks[0].ssm.A_log))
    d_after = np.asarray(keras.ops.convert_to_numpy(model.blocks[0].ssm.D))
    assert not np.array_equal(a_before, a_after), "A_log did not receive gradients!"
    assert not np.array_equal(d_before, d_after), "D did not receive gradients!"

