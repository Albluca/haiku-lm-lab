"""Backend-agnostic Sparse Mixture-of-Experts (MoE) Transformer SLM in Keras 3.

Why compare Sparse MoE against a Dense Transformer on 5-7-5 haikus?
    In `models_keras.py`, every token passes through the exact same dense SwiGLU
    FFN (`ffn_hidden=688`). A Sparse MoE replaces that FFN with `E=8` smaller
    SwiGLU experts (`expert_hidden=344` each) and a learned linear router that
    picks the **top-2 experts per token**:
      - Active FFN width per token: `2 * 344 = 688` (identical compute/width to NB01!).
      - Active trainable params per token: **6,607,104 (~6.61M)** vs. Dense **6.59M**
        (+0.25% from the tiny 2,048-param router per block).
      - Total trainable params (all 8 experts): **19,288,320 (~19.29M)** — nearly
        3× the capacity to specialize experts across rhythm, punctuation, topic
        words, and poetic imagery without increasing active params per token!

    To prevent router collapse (all tokens routed to 1 expert), we add the
    Switch / Mixtral auxiliary load-balancing loss *only during training*
    (`training=True`) so validation loss remains pure cross-entropy, directly
    comparable against Notebook 01 (Dense) and Notebook 05 (Mamba).

Exact parameter count math (default `MoEConfig`):
    - Tied token embedding (4096 * 256)                 =  1,048,576
    - Per block:
        * GQA attention (`q, k, v, o`, reused)          =    163,840
        * 2x RMSNorm scale vectors (2 * 256)            =        512
        * Router (256 -> 8, no bias)                    =      2,048
        * 1 SwiGLU expert (256 <-> 344, x3)             =    264,192
        * 8 experts total                               =  2,113,536
        * Block total trainable                         =  2,279,936
        * Block active trainable (top_k=2 experts)      =    694,784
    - 8 blocks total trainable                          = 18,239,488
    - Final RMSNorm                                     =        256
    - Total trainable parameters                        = 19,288,320 (~19.29M)
    - Non-trainable RoPE buffers (8 * 2 * 64 * 32)      =     32,768
    - Total `model.count_params()`                      = 19,321,088 (~19.32M)
    - Active trainable parameters per token             =  6,607,104 (~6.61M)
"""

from __future__ import annotations

from dataclasses import dataclass

import keras
import numpy as np
from keras import layers, ops

from .models_keras import GroupedQueryAttention, RMSNorm, SLMConfig


@dataclass(frozen=True)
class MoEConfig:
    """Hyperparameters for the Sparse MoE Transformer Haiku-SLM (~6.61M active)."""

    vocab_size: int = 4096
    seq_len: int = 64
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    n_experts: int = 8
    top_k: int = 2
    expert_hidden: int = 344
    aux_loss_coef: float = 0.01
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
        if not (1 <= self.top_k <= self.n_experts):
            raise ValueError(f"top_k ({self.top_k}) must satisfy 1 <= top_k <= n_experts ({self.n_experts}).")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_attn_slm_config(self) -> SLMConfig:
        """Convert shared attention dimensions into `SLMConfig` to reuse GQA."""
        return SLMConfig(
            vocab_size=self.vocab_size,
            seq_len=self.seq_len,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            ffn_hidden=self.top_k * self.expert_hidden,
            dropout=self.dropout,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
            tie_word_embeddings=self.tie_word_embeddings,
        )


class SparseMoEFFN(layers.Layer):
    """Top-K Sparse Mixture-of-Experts SwiGLU FFN with Switch load-balancing loss.

    For `n_experts=8` and `seq_len=64`, evaluating all experts with static-shape
    batched `ops.einsum` and masking by the renormalized top-k router weights is
    clean, XLA-friendly, and identical across JAX and PyTorch backends (no dynamic
    scatter/gather shapes).
    """

    def __init__(self, cfg: MoEConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.expert_hidden = cfg.expert_hidden
        self.aux_loss_coef = cfg.aux_loss_coef

        init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.router = layers.Dense(cfg.n_experts, use_bias=False, kernel_initializer=init, name="router")
        self.w_gate = self.add_weight(
            name="w_gate",
            shape=(cfg.n_experts, cfg.d_model, cfg.expert_hidden),
            initializer=init,
            trainable=True,
        )
        self.w_up = self.add_weight(
            name="w_up",
            shape=(cfg.n_experts, cfg.d_model, cfg.expert_hidden),
            initializer=init,
            trainable=True,
        )
        self.w_down = self.add_weight(
            name="w_down",
            shape=(cfg.n_experts, cfg.expert_hidden, cfg.d_model),
            initializer=init,
            trainable=True,
        )
        self.dropout = layers.Dropout(cfg.dropout)

    def route_stats(self, x):
        """Return `(router_probs [B, T, E], top_idx [B, T, K])` in float32."""
        logits = ops.cast(self.router(x), "float32")
        probs = ops.softmax(logits, axis=-1)
        _, top_idx = ops.top_k(probs, k=self.top_k)
        return probs, top_idx

    def call(self, x, training: bool = False):
        logits = ops.cast(self.router(x), "float32")
        probs = ops.softmax(logits, axis=-1)  # [B, T, E]

        top_vals, top_idx = ops.top_k(probs, k=self.top_k)  # [B, T, K]
        top_vals = top_vals / (ops.sum(top_vals, axis=-1, keepdims=True) + 1e-9)

        one_hot = ops.one_hot(top_idx, self.n_experts, dtype="float32")  # [B, T, K, E]
        routing_weights = ops.sum(one_hot * ops.expand_dims(top_vals, axis=-1), axis=-2)  # [B, T, E]

        # Switch/Mixtral auxiliary load-balancing loss: E * sum_e(f_e * P_e).
        # Applied ONLY during training so val_loss stays pure cross-entropy!
        if training and self.aux_loss_coef > 0.0:
            dispatch_mask = ops.sum(one_hot, axis=-2)  # [B, T, E]
            f = ops.mean(dispatch_mask, axis=(0, 1)) / float(self.top_k)
            p = ops.mean(probs, axis=(0, 1))
            aux_loss = self.aux_loss_coef * float(self.n_experts) * ops.sum(f * p)
            self.add_loss(aux_loss)

        w_gate = ops.cast(self.w_gate, x.dtype)
        w_up = ops.cast(self.w_up, x.dtype)
        w_down = ops.cast(self.w_down, x.dtype)

        gate = ops.silu(ops.einsum("btd,edh->bteh", x, w_gate))
        up = ops.einsum("btd,edh->bteh", x, w_up)
        expert_out = ops.einsum("bteh,ehd->bted", gate * up, w_down)
        combined = ops.einsum("bted,bte->btd", expert_out, ops.cast(routing_weights, x.dtype))
        return self.dropout(combined, training=training)


class MoETransformerBlock(layers.Layer):
    """Pre-Norm decoder block: `x -> x + GQA(Norm(x)) -> x + SparseMoE(Norm(x))`."""

    def __init__(self, cfg: MoEConfig, **kwargs):
        super().__init__(**kwargs)
        attn_cfg = cfg.to_attn_slm_config()
        self.attn_norm = RMSNorm(eps=cfg.rms_norm_eps, name="attn_norm")
        self.attn = GroupedQueryAttention(attn_cfg, name="attn")
        self.ffn_norm = RMSNorm(eps=cfg.rms_norm_eps, name="ffn_norm")
        self.moe = SparseMoEFFN(cfg, name="moe")
        self.resid_dropout = layers.Dropout(cfg.dropout)

    def call(self, x, training: bool = False):
        h = x + self.resid_dropout(self.attn(self.attn_norm(x), training=training), training=training)
        return h + self.moe(self.ffn_norm(h), training=training)


class HaikuMoEKeras(keras.Model):
    """Backend-agnostic Sparse MoE Transformer SLM (~6.61M active / ~19.29M total)."""

    def __init__(self, cfg: MoEConfig, **kwargs):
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
        self.blocks = [MoETransformerBlock(cfg, name=f"block_{i}") for i in range(cfg.n_layers)]
        self.final_norm = RMSNorm(eps=cfg.rms_norm_eps, name="final_norm")
        self.lm_head = (
            None
            if cfg.tie_word_embeddings
            else layers.Dense(cfg.vocab_size, use_bias=False, kernel_initializer=init, name="lm_head")
        )

    def call(self, input_ids, training: bool = False):
        """Forward pass: `input_ids` `[B, T]` -> logits `[B, T, vocab_size]`."""
        x = self.emb_dropout(self.token_emb(input_ids), training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.final_norm(x)

        if self.cfg.tie_word_embeddings:
            emb_w = ops.cast(self.token_emb.embeddings, x.dtype)
            return ops.cast(ops.matmul(x, ops.transpose(emb_w)), "float32")
        assert self.lm_head is not None
        return ops.cast(self.lm_head(x), "float32")


def build_moe_keras(cfg: MoEConfig | None = None) -> HaikuMoEKeras:
    """Instantiate and eagerly build `HaikuMoEKeras` so weights & param counts exist."""
    config = cfg or MoEConfig()
    model = HaikuMoEKeras(config, name="haiku_moe_keras")
    dummy = ops.zeros((1, config.seq_len), dtype="int32")
    _ = model(dummy, training=False)
    return model


def count_parameters(model: keras.Model) -> int:
    """Return total parameter count for a built Keras 3 model."""
    return int(model.count_params())


def count_active_parameters(cfg: MoEConfig) -> int:
    """Exact number of trainable parameters active per token in `HaikuMoEKeras`."""
    emb = cfg.vocab_size * cfg.d_model
    lm_head = 0 if cfg.tie_word_embeddings else cfg.d_model * cfg.vocab_size
    head_dim = cfg.head_dim
    attn_per_block = (
        cfg.d_model * (cfg.n_heads * head_dim)
        + 2 * cfg.d_model * (cfg.n_kv_heads * head_dim)
        + cfg.d_model * cfg.d_model
    )
    norms_per_block = 2 * cfg.d_model
    router_per_block = cfg.d_model * cfg.n_experts
    active_experts_per_block = cfg.top_k * (3 * cfg.d_model * cfg.expert_hidden)
    block_active = attn_per_block + norms_per_block + router_per_block + active_experts_per_block
    return emb + lm_head + cfg.n_layers * block_active + cfg.d_model


def inspect_routing(model: HaikuMoEKeras, input_ids: np.ndarray) -> list[dict[str, object]]:
    """Measure per-layer expert load fractions & normalized routing entropy `[0, 1]`.

    A balanced router shows load fractions near `1 / n_experts` and normalized
    entropy close to `1.0`. Collapsed routing spikes on 1–2 experts with entropy
    dropping near `0.0`.
    """
    x = model.token_emb(np.asarray(input_ids, dtype=np.int32))
    n_experts = model.cfg.n_experts
    max_entropy = float(np.log(n_experts)) if n_experts > 1 else 1.0
    stats: list[dict[str, object]] = []

    for i, block in enumerate(model.blocks):
        h = x + block.attn(block.attn_norm(x), training=False)
        normed = block.ffn_norm(h)
        probs, top_idx = block.moe.route_stats(normed)
        probs_np = ops.convert_to_numpy(probs).astype(np.float64)
        idx_np = ops.convert_to_numpy(top_idx).reshape(-1)

        counts = np.bincount(idx_np, minlength=n_experts).astype(np.float64)
        load_frac = counts / max(counts.sum(), 1.0)
        mean_prob = probs_np.mean(axis=(0, 1))
        # Entropy of actual top-k dispatch load (spots collapse even if soft probs look flat).
        entropy = float(-np.sum(load_frac * np.log(np.clip(load_frac, 1e-12, 1.0))) / max_entropy)
        stats.append(
            {
                "layer": i,
                "load_fractions": [round(float(v), 4) for v in load_frac],
                "mean_router_probs": [round(float(v), 4) for v in mean_prob],
                "normalized_entropy": round(entropy, 4),
            }
        )
        x = h + block.moe(normed, training=False)

    return stats
