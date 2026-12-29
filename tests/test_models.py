"""CPU unit tests for `models_torch.py` and `models_keras.py`.

Key guarantees checked:
  1. Both SLMs sit inside the ~5M–10M parameter target range (exact ~6.59M).
  2. Both SLMs return logits of shape `(batch, seq_len, vocab_size)`.
  3. Causal invariance: changing future tokens never perturbs earlier logits.
  4. **Exact numerical parity** between uncached full-prefix forward pass and
     KV-cached prefill + incremental decode in PyTorch (`atol=1e-5`).
  5. **Exact greedy token-for-token parity** between `generate_uncached` and
     `generate_cached` in PyTorch across multiple prompt lengths & batch sizes.
"""

import os

import pytest

torch = pytest.importorskip("torch")

from haiku_lab.models_torch import (  # noqa: E402
    KVCache,
    TorchSLMConfig,
    build_torch_slm,
    count_parameters as count_torch_params,
    generate_cached,
    generate_uncached,
)


def test_torch_slm_param_count_and_shapes():
    cfg = TorchSLMConfig()
    model = build_torch_slm(cfg)
    model.eval()
    n_params = count_torch_params(model)
    assert 5_000_000 <= n_params <= 10_000_000
    assert n_params == 6_590_720

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 16, cfg.vocab_size)


def test_torch_slm_causal_invariance():
    torch.manual_seed(0)
    cfg = TorchSLMConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, dropout=0.0)
    model = build_torch_slm(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 7) % cfg.vocab_size

    with torch.no_grad():
        l1 = model(x1)
        l2 = model(x2)
    assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-5)


def test_torch_kv_cache_logit_and_greedy_token_parity():
    torch.manual_seed(123)
    cfg = TorchSLMConfig(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=128, seq_len=48, dropout=0.0)
    model = build_torch_slm(cfg).eval()

    # 1. Exact logit parity: full uncached forward vs. prefill + chunked + 1-token cache decode.
    seq = torch.randint(0, cfg.vocab_size, (2, 15))
    with torch.no_grad():
        logits_full = model(seq, kv_cache=None)

        cache = KVCache(cfg.n_layers)
        l_prefill = model(seq[:, :7], kv_cache=cache)         # Case A: past_len == 0
        l_chunk = model(seq[:, 7:11], kv_cache=cache)         # Case C: past_len > 0, q_len > 1
        step_logits = []
        for pos in range(11, 15):
            step_logits.append(model(seq[:, pos : pos + 1], kv_cache=cache))  # Case B: q_len == 1
        logits_cached = torch.cat([l_prefill, l_chunk, *step_logits], dim=1)

    assert torch.allclose(logits_full, logits_cached, atol=1e-5)

    # 2. Exact greedy token-for-token parity across batch sizes.
    for bs in (1, 3):
        prompt = torch.randint(0, cfg.vocab_size, (bs, 5))
        tok_unc, _ = generate_uncached(model, prompt, max_new_tokens=16, temperature=0.0)
        tok_cac, _ = generate_cached(model, prompt, max_new_tokens=16, temperature=0.0)
        assert torch.equal(tok_unc, tok_cac)


def test_keras_slm_param_count_and_forward_parity():
    os.environ.setdefault("KERAS_BACKEND", "torch")
    keras = pytest.importorskip("keras")
    import numpy as np

    from haiku_lab.models_keras import SLMConfig, build_keras_slm, count_parameters as count_keras_params

    cfg = SLMConfig()
    model = build_keras_slm(cfg)
    n_keras = count_keras_params(model)
    n_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert 5_000_000 <= n_keras <= 10_000_000
    # Trainable params match PyTorch 1:1 (6,590,720); total also includes
    # 8 * 2 * 64 * 32 = 32,768 non-trainable RoPE cos/sin buffer entries.
    assert n_trainable == 6_590_720
    assert n_keras == 6_623_488

    x = np.random.default_rng(42).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    logits = keras.ops.convert_to_numpy(model(x, training=False))
    assert logits.shape == (2, 16, cfg.vocab_size)


def test_keras_generate_static_jit_parity_and_fresh_weights():
    os.environ.setdefault("KERAS_BACKEND", "jax")
    keras = pytest.importorskip("keras")
    import numpy as np

    from haiku_lab.models_keras import SLMConfig, build_keras_slm, generate_keras

    cfg = SLMConfig(vocab_size=64, seq_len=24, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=64, dropout=0.0)
    model = build_keras_slm(cfg)

    def _eager_greedy(prompt_ids: list[int], max_new: int) -> list[int]:
        toks = list(prompt_ids)
        for _ in range(max_new):
            window = toks[-cfg.seq_len :]
            x = np.asarray([window], dtype=np.int32)
            logits = keras.ops.convert_to_numpy(model(x, training=False))[0, -1]
            toks.append(int(np.argmax(logits)))
        return toks

    prompt = [1, 5, 12, 7]
    assert generate_keras(model, prompt, max_new_tokens=10, temperature=0.0) == _eager_greedy(prompt, 10)

    # Mutate embedding weights and verify cached JIT function picks up fresh values.
    emb = model.token_emb.embeddings
    arr = keras.ops.convert_to_numpy(emb).copy()
    rng = np.random.default_rng(99)
    arr += rng.normal(0.0, 0.25, size=arr.shape).astype(arr.dtype)
    emb.assign(arr)

    assert generate_keras(model, prompt, max_new_tokens=10, temperature=0.0) == _eager_greedy(prompt, 10)
