"""Backend-agnostic ~6.59M-parameter decoder-only Transformer SLM in Keras 3.

Why Keras 3 here?
    This module uses **exclusively** `keras.ops` and `keras.layers` (no direct
    `jax`, `torch`, or `tensorflow` imports), so Notebook 01 can run the exact
    same model definition on BOTH `KERAS_BACKEND=jax` and `KERAS_BACKEND=torch`
    for a strictly controlled throughput benchmark on Colab L4 (`bfloat16`).

Architecture (mirrors `models_torch.py` 1:1 — modern Llama/Gemma-style decoder):
    - Token Embeddings (tied with LM head)
    - Pre-Norm Residual Blocks (`n_layers=8`):
        * RMSNorm (no mean-centering, computed in float32 for bf16 stability)
        * Grouped-Query Attention (GQA: 8 Q heads / 2 KV heads, 4:1 ratio)
          with Rotary Position Embeddings (RoPE)
        * SwiGLU Feed-Forward Network (`silu(gate(x)) * up(x) -> down`)
    - Final RMSNorm + tied linear LM head

Exact parameter count math (default `SLMConfig`):
    - Token embedding (tied): 4096 * 256                 = 1,048,576
    - Per block:
        * q_proj (256 -> 256) + o_proj (256 -> 256)      =   131,072
        * k_proj (256 -> 64)  + v_proj (256 -> 64)       =    32,768
        * SwiGLU gate/up/down (256 <-> 688, x3)          =   528,384
        * 2x RMSNorm scale vectors (2 * 256)             =       512
        * Block subtotal                                 =   692,736
    - 8 blocks: 8 * 692,736                              = 5,541,888
    - Final RMSNorm                                      =       256
    - Total parameters                                   = 6,590,720 (~6.59M)

That sits right in the sweet spot for a haiku-only corpus: large enough to
learn syntax, imagery, and 5-7-5 rhythmic patterns without severely overfitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import keras
import numpy as np
from keras import layers, ops


@dataclass(frozen=True)
class SLMConfig:
    """Shared hyperparameters for the ~6.59M Haiku-SLM (identical to PyTorch)."""

    vocab_size: int = 4096
    seq_len: int = 64
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 688          # ~8/3 * d_model, rounded to multiple of 16
    dropout: float = 0.1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(layers.Layer):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Unlike LayerNorm, RMSNorm skips mean subtraction and has no bias vector,
    reducing memory traffic and kernel overhead while matching convergence.
    We cast to `float32` for the mean-of-squares computation so `mixed_bfloat16`
    training never loses precision on small variance values.
    """

    def __init__(self, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def build(self, input_shape):
        dim = int(input_shape[-1])
        self.scale = self.add_weight(
            name="scale",
            shape=(dim,),
            initializer="ones",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        input_dtype = x.dtype
        x_f32 = ops.cast(x, "float32")
        mean_sq = ops.mean(ops.square(x_f32), axis=-1, keepdims=True)
        normed = x_f32 * ops.rsqrt(mean_sq + self.eps)
        return ops.cast(normed, input_dtype) * self.scale


def _precompute_rope_tables(seq_len: int, head_dim: int, theta: float = 10000.0):
    """Precompute cosine & sine rotary tables of shape `(seq_len, head_dim)`.

    We use the standard *rotate-half* parameterization (matching Hugging Face
    Llama/Gemma and `models_torch.py`): each head vector `x` of length `D` is
    split into `[x_first, x_second]` of length `D/2`, and rotated by angle
    `pos * inv_freq`.
    """
    half = head_dim // 2
    # Frequencies decay geometrically from 1.0 down to ~1/theta.
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) / half))
    positions = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)          # [seq_len, D/2]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [seq_len, D]
    return np.cos(emb), np.sin(emb)


def _apply_rope(x, cos, sin):
    """Apply rotary position embeddings to `x` of shape `(B, H, T, D)`.

    `cos` and `sin` are sliced to `(1, 1, T, D)` so they broadcast cleanly over
    batch `B` and attention head `H`.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = ops.concatenate([-x2, x1], axis=-1)
    # Cast rotary tables to x's compute dtype so mixed_bfloat16 stays fast.
    cos_t = ops.cast(cos, x.dtype)
    sin_t = ops.cast(sin, x.dtype)
    return (x * cos_t) + (rotated * sin_t)


class GroupedQueryAttention(layers.Layer):
    """Causal Grouped-Query Attention (GQA) with RoPE (Ainslie et al., 2023).

    With `n_heads=8` and `n_kv_heads=2`, each Key/Value head is shared across
    `n_rep=4` Query heads. This shrinks KV projections and KV-cache memory by
    4x while preserving virtually identical modeling capacity on short poetry.
    """

    def __init__(self, cfg: SLMConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.q_proj = layers.Dense(cfg.n_heads * self.head_dim, use_bias=False, kernel_initializer=init, name="q_proj")
        self.k_proj = layers.Dense(cfg.n_kv_heads * self.head_dim, use_bias=False, kernel_initializer=init, name="k_proj")
        self.v_proj = layers.Dense(cfg.n_kv_heads * self.head_dim, use_bias=False, kernel_initializer=init, name="v_proj")
        self.o_proj = layers.Dense(cfg.d_model, use_bias=False, kernel_initializer=init, name="o_proj")
        self.attn_dropout = layers.Dropout(cfg.dropout)

        # Store RoPE tables as non-trainable weights so they track device
        # placement cleanly under both JAX `jit` and PyTorch backends, and
        # survive `.save()` / `.load_model()` round-trips in Colab.
        cos_np, sin_np = _precompute_rope_tables(cfg.seq_len, self.head_dim, cfg.rope_theta)
        self._rope_cos = self.add_weight(
            name="rope_cos",
            shape=cos_np.shape,
            dtype="float32",
            initializer=keras.initializers.Constant(cos_np),
            trainable=False,
        )
        self._rope_sin = self.add_weight(
            name="rope_sin",
            shape=sin_np.shape,
            dtype="float32",
            initializer=keras.initializers.Constant(sin_np),
            trainable=False,
        )

    def call(self, x, training: bool = False):
        shape = ops.shape(x)
        batch_size = shape[0]
        seq_len = shape[1]

        # 1. Project input `[B, T, d_model]` into Q, K, V and split heads.
        q = self.q_proj(x)  # [B, T, n_heads * head_dim]
        k = self.k_proj(x)  # [B, T, n_kv_heads * head_dim]
        v = self.v_proj(x)  # [B, T, n_kv_heads * head_dim]

        q = ops.transpose(ops.reshape(q, (batch_size, seq_len, self.n_heads, self.head_dim)), (0, 2, 1, 3))
        k = ops.transpose(ops.reshape(k, (batch_size, seq_len, self.n_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = ops.transpose(ops.reshape(v, (batch_size, seq_len, self.n_kv_heads, self.head_dim)), (0, 2, 1, 3))

        # 2. Apply RoPE to Q and K (NOT V — positional rotation preserves dot products).
        cos = ops.reshape(self._rope_cos[:seq_len], (1, 1, seq_len, self.head_dim))
        sin = ops.reshape(self._rope_sin[:seq_len], (1, 1, seq_len, self.head_dim))
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # 3. Expand K/V heads to match Query head count for GQA.
        if self.n_rep > 1:
            k = ops.repeat(k, self.n_rep, axis=1)  # [B, n_heads, T, head_dim]
            v = ops.repeat(v, self.n_rep, axis=1)  # [B, n_heads, T, head_dim]

        # 4. Scaled dot-product attention computed in float32 for numerical stability.
        # Shape: [B, n_heads, T, T]
        attn_logits = ops.matmul(ops.cast(q, "float32"), ops.cast(ops.transpose(k, (0, 1, 3, 2)), "float32")) * self.scale

        # Causal mask: position i may only attend to keys j <= i (lower triangle).
        idx = ops.arange(seq_len)
        causal_mask = idx[:, None] >= idx[None, :]                 # [T, T], bool
        causal_mask = ops.reshape(causal_mask, (1, 1, seq_len, seq_len))
        attn_logits = ops.where(causal_mask, attn_logits, -1e9)

        attn_weights = ops.softmax(attn_logits, axis=-1)
        attn_weights = ops.cast(attn_weights, x.dtype)
        attn_weights = self.attn_dropout(attn_weights, training=training)

        # 5. Weighted sum over values `[B, n_heads, T, head_dim]` -> `[B, T, d_model]`.
        out = ops.matmul(attn_weights, v)
        out = ops.transpose(out, (0, 2, 1, 3))
        out = ops.reshape(out, (batch_size, seq_len, self.cfg.d_model))
        return self.o_proj(out)


class SwiGLUFFN(layers.Layer):
    """SwiGLU gated feed-forward block (Shazeer, 2020): `down(silu(gate(x)) * up(x))`."""

    def __init__(self, cfg: SLMConfig, **kwargs):
        super().__init__(**kwargs)
        init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.gate_proj = layers.Dense(cfg.ffn_hidden, use_bias=False, kernel_initializer=init, name="gate_proj")
        self.up_proj = layers.Dense(cfg.ffn_hidden, use_bias=False, kernel_initializer=init, name="up_proj")
        self.down_proj = layers.Dense(cfg.d_model, use_bias=False, kernel_initializer=init, name="down_proj")
        self.dropout = layers.Dropout(cfg.dropout)

    def call(self, x, training: bool = False):
        gated = ops.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated), training=training)


class TransformerBlock(layers.Layer):
    """Pre-Norm decoder block: `x -> x + Attn(Norm(x)) -> x + FFN(Norm(x))`."""

    def __init__(self, cfg: SLMConfig, **kwargs):
        super().__init__(**kwargs)
        self.attn_norm = RMSNorm(eps=cfg.rms_norm_eps, name="attn_norm")
        self.attn = GroupedQueryAttention(cfg, name="attn")
        self.ffn_norm = RMSNorm(eps=cfg.rms_norm_eps, name="ffn_norm")
        self.ffn = SwiGLUFFN(cfg, name="ffn")
        self.resid_dropout = layers.Dropout(cfg.dropout)

    def call(self, x, training: bool = False):
        h = x + self.resid_dropout(self.attn(self.attn_norm(x), training=training), training=training)
        out = h + self.ffn(self.ffn_norm(h), training=training)
        return out


class HaikuSLMKeras(keras.Model):
    """Backend-agnostic Keras 3 decoder-only Transformer SLM (~6.59M params)."""

    def __init__(self, cfg: SLMConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.token_emb = layers.Embedding(
            input_dim=cfg.vocab_size,
            output_dim=cfg.d_model,
            embeddings_initializer=init,
            name="token_emb",
        )
        self.emb_dropout = layers.Dropout(cfg.dropout)
        self.blocks = [TransformerBlock(cfg, name=f"block_{i}") for i in range(cfg.n_layers)]
        self.final_norm = RMSNorm(eps=cfg.rms_norm_eps, name="final_norm")
        self.lm_head = (
            None
            if cfg.tie_word_embeddings
            else layers.Dense(cfg.vocab_size, use_bias=False, kernel_initializer=init, name="lm_head")
        )

    def call(self, input_ids, training: bool = False):
        """Forward pass: `input_ids` `[B, T]` -> logits `[B, T, vocab_size]`."""
        x = self.token_emb(input_ids)
        x = self.emb_dropout(x, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.final_norm(x)

        if self.cfg.tie_word_embeddings:
            # Share embedding weights with output projection to save ~1.05M params
            # and regularize token geometry on a small haiku-only vocabulary.
            # Cast output logits to float32 so mixed_bfloat16 cross-entropy stays exact.
            emb_w = ops.cast(self.token_emb.embeddings, x.dtype)
            return ops.cast(ops.matmul(x, ops.transpose(emb_w)), "float32")
        assert self.lm_head is not None
        return ops.cast(self.lm_head(x), "float32")


def build_keras_slm(cfg: SLMConfig | None = None) -> HaikuSLMKeras:
    """Instantiate and eagerly build `HaikuSLMKeras` so weights & param counts exist."""
    config = cfg or SLMConfig()
    model = HaikuSLMKeras(config, name="haiku_slm_keras")
    # Build weights eagerly with a dummy token batch (batch=1, seq_len=cfg.seq_len).
    dummy = ops.zeros((1, config.seq_len), dtype="int32")
    _ = model(dummy, training=False)
    return model


def count_parameters(model: keras.Model) -> int:
    """Return total parameter count for a built Keras 3 model."""
    return int(model.count_params())


def generate_keras(
    model: keras.Model,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 40,
    eos_token_id: int | None = None,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> list[int]:
    """Autoregressive decoding loop with static-shape padding & JAX JIT caching.

    Why static-shape padding matters:
        Passing a growing sequence length `(1, t)` into an unjitted Keras/JAX
        model forces XLA to recompile a new graph for every length `1..seq_len`
        (~814s / 4.9 tok/s for 200 haikus on L4). Right-padding every step to
        fixed `(1, max_ctx)` and calling a cached `@jax.jit` wrapper around
        `model.stateless_call` compiles **once** and runs every step cleanly on
        strictly causal models (`HaikuSLMKeras`, `HaikuMambaKeras`, `HaikuMoEKeras`).
    """
    rng = np.random.default_rng(seed)
    tokens = list(prompt_ids)
    max_ctx = int(model.cfg.seq_len)
    backend = keras.backend.backend()

    x_pad = np.zeros((1, max_ctx), dtype=np.int32)

    if backend == "jax":
        import jax

        jit_fn = getattr(model, "_haiku_jit_forward", None)
        if jit_fn is None:
            def _forward(trainable_vars, non_trainable_vars, x):
                logits, _ = model.stateless_call(
                    trainable_vars,
                    non_trainable_vars,
                    x,
                    training=False,
                )
                return logits

            jit_fn = jax.jit(_forward)
            setattr(model, "_haiku_jit_forward", jit_fn)

        # Read fresh weight arrays on every call so `load_weights()` stays exact.
        trainable_vars = [v.value for v in model.trainable_variables]
        non_trainable_vars = [v.value for v in model.non_trainable_variables]

        def _next_logits(pos: int) -> np.ndarray:
            logits = jit_fn(trainable_vars, non_trainable_vars, x_pad)
            return np.asarray(logits[0, pos], dtype=np.float64)

    elif backend == "torch":
        import torch

        def _next_logits(pos: int) -> np.ndarray:
            with torch.no_grad():
                logits = model(x_pad, training=False)
                return ops.convert_to_numpy(logits[0, pos]).astype(np.float64)

    else:
        def _next_logits(pos: int) -> np.ndarray:
            logits = model(x_pad, training=False)
            return ops.convert_to_numpy(logits[0, pos]).astype(np.float64)

    for _ in range(max_new_tokens):
        window = tokens[-max_ctx:]
        pos = len(window) - 1
        x_pad[0, : pos + 1] = window
        if pos + 1 < max_ctx:
            x_pad[0, pos + 1 :] = 0
        logits = _next_logits(pos)

        if temperature <= 0.0:
            next_id = int(np.argmax(logits))
        else:
            logits = logits / temperature
            if 0 < top_k < logits.shape[0]:
                # Keep only the top_k logits to prevent sampling low-probability garbage.
                cutoff = np.partition(logits, -top_k)[-top_k]
                logits = np.where(logits >= cutoff, logits, -np.inf)
            logits = logits - np.max(logits)
            probs = np.exp(logits)
            probs = probs / np.sum(probs)
            next_id = int(rng.choice(len(probs), p=probs))

        tokens.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break

    return tokens
