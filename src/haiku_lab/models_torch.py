"""Native PyTorch ~6.59M-parameter decoder-only Transformer SLM with KV-cache.

Architecture (exact 1:1 structural twin of `models_keras.py`):
    - Token Embeddings (tied with `lm_head.weight`)
    - 8 Pre-Norm Decoder Blocks:
        * RMSNorm (computed in float32 for `bfloat16` safety)
        * Grouped-Query Attention (8 Q heads / 2 KV heads, RoPE, PyTorch 2.x
          `F.scaled_dot_product_attention` — automatically uses FlashAttention
          / memory-efficient kernels on Colab L4/A100!)
        * SwiGLU Feed-Forward Network (`silu(gate(x)) * up(x) -> down`)
    - Final RMSNorm + tied LM head

Exact parameter count (default `TorchSLMConfig`):
    - Tied embeddings: 4096 * 256        = 1,048,576
    - 8 blocks * 692,736 params/block    = 5,541,888
    - Final RMSNorm                      =       256
    - Total                              = 6,590,720 (~6.59M params)

Why an explicit `KVCache`?
    During autoregressive generation, naive decoding recomputes Keys & Values
    for *every* prior token at every step — O(T^2) attention work per haiku.
    Caching past `(K, V)` tensors per layer reduces each decode step to O(T)
    projection + attention over the cached prefix.
    `tests/test_models.py` proves **exact numerical parity** between uncached
    full-prefix forward passes and cached prefill + incremental decode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TorchSLMConfig:
    """Shared hyperparameters for the ~6.59M Haiku-SLM (matches `SLMConfig`)."""

    vocab_size: int = 4096
    seq_len: int = 64
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 688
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


class KVCache:
    """Per-layer Key/Value cache storing past attention states during decoding.

    Each entry `layer_idx` holds a tuple `(k, v)` of tensors with shape:
        `[batch_size, n_kv_heads, cached_seq_len, head_dim]`
    Because GQA uses only 2 KV heads instead of 8, cache memory is 4x smaller.
    """

    def __init__(self, n_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers

    def get_seq_len(self, layer_idx: int) -> int:
        k = self.keys[layer_idx]
        return 0 if k is None else int(k.size(2))

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new `(k_new, v_new)` tokens along dim=2 and return full history."""
        k_prev = self.keys[layer_idx]
        v_prev = self.values[layer_idx]
        if k_prev is None or v_prev is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([k_prev, k_new], dim=2)
            v_all = torch.cat([v_prev, v_new], dim=2)
        self.keys[layer_idx] = k_all
        self.values[layer_idx] = v_all
        return k_all, v_all

    def reset(self) -> None:
        for i in range(len(self.keys)):
            self.keys[i] = None
            self.values[i] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(x.dtype)) * self.weight


def _build_rope_tables(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build float32 RoPE cosine/sine buffers `[seq_len, head_dim]`."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)          # [seq_len, head_dim / 2]
    emb = torch.cat([freqs, freqs], dim=-1)           # [seq_len, head_dim]
    return torch.cos(emb), torch.sin(emb)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE to `x` `[B, H, T, D]` with `cos/sin` `[1, 1, T, D]`."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos.to(x.dtype)) + (rotated * sin.to(x.dtype))


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE, SDPA, and explicit KV-cache."""

    def __init__(self, cfg: TorchSLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        cos, sin = _build_rope_tables(cfg.seq_len, self.head_dim, cfg.rope_theta)
        # persistent=False keeps deterministic rotary tables out of saved checkpoints.
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        batch_size, q_len, _ = x.shape

        # 1. Project & reshape into `[B, H, T, head_dim]`.
        q = self.q_proj(x).view(batch_size, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 2. RoPE position offset accounts for any tokens already sitting in KV-cache.
        past_len = kv_cache.get_seq_len(self.layer_idx) if kv_cache is not None else 0
        total_len = past_len + q_len
        if total_len > self.cfg.seq_len:
            raise ValueError(
                f"Sequence length {total_len} exceeds model max seq_len={self.cfg.seq_len}."
            )
        cos = self.rope_cos[past_len:total_len].view(1, 1, q_len, self.head_dim)
        sin = self.rope_sin[past_len:total_len].view(1, 1, q_len, self.head_dim)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # 3. Update KV-cache BEFORE repeating heads so we only cache `n_kv_heads`!
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        # 4. Repeat KV heads so shapes align with Q heads (`n_rep = n_heads // n_kv_heads`).
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 5. Scaled dot-product attention with CAREFUL causal mask handling:
        #    Case A: `past_len == 0` -> standard causal self-attention (`is_causal=True`).
        #    Case B: `past_len > 0` and `q_len == 1` -> single decode token attends to
        #            ALL cached keys (setting `is_causal=True` here would BUGGILY mask
        #            everything except key 0!). So `is_causal=False` is mandatory.
        #    Case C: `past_len > 0` and `q_len > 1` -> chunked prefill into existing
        #            cache requires an explicit boolean mask `[q_len, total_len]`.
        dropout_p = self.dropout_p if self.training else 0.0
        if past_len == 0:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        elif q_len == 1:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )
        else:
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)  # [q_len, 1]
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)         # [1, total_len]
            causal_mask = (q_pos >= k_pos)                                           # [q_len, total_len]
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
            )

        # 6. Merge heads back to `[B, q_len, d_model]` and project out.
        out = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.cfg.d_model)
        return self.o_proj(out)


class SwiGLUFFN(nn.Module):
    """SwiGLU gated MLP: `down(silu(gate(x)) * up(x))`."""

    def __init__(self, cfg: TorchSLMConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm decoder Transformer block with residual connections."""

    def __init__(self, cfg: TorchSLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        h = x + self.resid_dropout(self.attn(self.attn_norm(x), kv_cache=kv_cache))
        return h + self.ffn(self.ffn_norm(h))


class HaikuSLMTorch(nn.Module):
    """Native PyTorch decoder-only Transformer SLM (~6.59M params, KV-cache ready)."""

    def __init__(self, cfg: TorchSLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Initialize weights first, then tie embeddings so both share one tensor.
        self.apply(self._init_weights)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Forward pass: `input_ids` `[B, T]` -> logits `[B, T, vocab_size]`."""
        x = self.emb_dropout(self.token_emb(input_ids))
        for block in self.blocks:
            x = block(x, kv_cache=kv_cache)
        x = self.final_norm(x)
        return self.lm_head(x)


def build_torch_slm(cfg: TorchSLMConfig | None = None) -> HaikuSLMTorch:
    """Construct a `HaikuSLMTorch` instance using default or custom config."""
    return HaikuSLMTorch(cfg or TorchSLMConfig())


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameters (tied weights are counted once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample or argmax the next token ID `[B, 1]` from last-step logits `[B, V]`."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature
    if 0 < top_k < scaled.size(-1):
        top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = top_vals[:, -1:].expand_as(scaled)
        scaled = torch.where(scaled >= cutoff, scaled, torch.full_like(scaled, float("-inf")))
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_uncached(
    model: HaikuSLMTorch,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 40,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int = 40,
    seed: int | None = 42,
) -> tuple[torch.Tensor, float]:
    """Autoregressive generation WITHOUT KV-cache (baseline for benchmarking).

    Re-runs the entire sequence prefix at every decode step (`O(T^2)` work).
    Returns `(full_token_ids [B, T_prompt + T_gen], elapsed_seconds)`.
    """
    was_training = model.training
    model.eval()
    gen: torch.Generator | None = None
    if temperature > 0.0 and seed is not None:
        gen = torch.Generator(device=prompt_ids.device)
        gen.manual_seed(seed)

    tokens = prompt_ids.clone()
    finished = torch.zeros(tokens.size(0), dtype=torch.bool, device=tokens.device)
    max_ctx = model.cfg.seq_len

    if tokens.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(max_new_tokens):
        window = tokens[:, -max_ctx:]
        logits = model(window, kv_cache=None)[:, -1, :]
        next_tok = _sample_next_token(logits, temperature=temperature, top_k=top_k, generator=gen)
        if eos_token_id is not None:
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_token_id), next_tok)
            finished = finished | (next_tok.squeeze(1) == eos_token_id)
        tokens = torch.cat([tokens, next_tok], dim=1)
        if eos_token_id is not None and bool(finished.all()):
            break

    if tokens.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if was_training:
        model.train()
    return tokens, elapsed


@torch.no_grad()
def generate_cached(
    model: HaikuSLMTorch,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 40,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int = 40,
    seed: int | None = 42,
) -> tuple[torch.Tensor, float]:
    """Autoregressive generation WITH explicit per-layer KV-cache.

    Phase 1 (Prefill): forward the prompt once to populate `KVCache`.
    Phase 2 (Decode):  feed **only** the newest single token `[B, 1]` at each
                       step, reusing cached K/V states (`O(T)` per step!).
    Stop safely if `total_len` reaches `model.cfg.seq_len` (no RoPE overflow).
    """
    was_training = model.training
    model.eval()
    gen: torch.Generator | None = None
    if temperature > 0.0 and seed is not None:
        gen = torch.Generator(device=prompt_ids.device)
        gen.manual_seed(seed)

    tokens = prompt_ids.clone()
    finished = torch.zeros(tokens.size(0), dtype=torch.bool, device=tokens.device)
    cache = KVCache(n_layers=model.cfg.n_layers)

    # Ensure prompt never exceeds model max context before prefill.
    window = tokens[:, -model.cfg.seq_len :]
    allowed_steps = min(max_new_tokens, max(0, model.cfg.seq_len - window.size(1)))

    if tokens.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Phase 1: Prefill prompt -> populates KV-cache for all layers.
    logits = model(window, kv_cache=cache)[:, -1, :]

    # Phase 2: Incremental 1-token decoding reusing cached K/V tensors.
    for step in range(allowed_steps):
        next_tok = _sample_next_token(logits, temperature=temperature, top_k=top_k, generator=gen)
        if eos_token_id is not None:
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_token_id), next_tok)
            finished = finished | (next_tok.squeeze(1) == eos_token_id)
        tokens = torch.cat([tokens, next_tok], dim=1)

        if (eos_token_id is not None and bool(finished.all())) or step == allowed_steps - 1:
            break
        logits = model(next_tok, kv_cache=cache)[:, -1, :]

    if tokens.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if was_training:
        model.train()
    return tokens, elapsed
