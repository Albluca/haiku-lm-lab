"""Backend-agnostic ~6.31M-parameter Selective SSM (Mamba-style) SLM in Keras 3.

Why compare a Selective SSM against a Transformer on 5-7-5 haikus?
    Standard decoder-only Transformers (`models_keras.py`) rely on causal
    self-attention (`O(T^2)` compute, KV-cache growing linearly with context `T`).
    A Mamba-style Selective State Space Model replaces attention *entirely* with:
      1. A short causal depthwise convolution (`d_conv=4`) for local n-gram mixing.
      2. An input-dependent (selective) continuous-time state space recurrence
         discretized per token:
             h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
             y_t = C_t^T h_t + D * x_t
      3. SiLU multiplicative gating (`y * silu(z)`).

    During training, `ops.scan` evaluates the linear recurrence over time while
    computing discretized `dA` and `dB_x` *per timestep* — keeping forward
    activation memory small instead of materializing `[B, T, d_inner, d_state]`
    tensors across the full sequence. On the JAX backend with `training=True`,
    `_run_scan` and `_scan_step` are wrapped with `jax.checkpoint`
    (`nothing_saveable`) to cut backward XLA temp buffers from `13.38 GiB` down
    to `~6.98 GiB` at `bs=128` (`~3.49 GiB` at `bs=64`) in `float32`. During
    autoregressive decoding, `MambaState` holds a *fixed-size* rolling buffer
    (`O(1)` memory regardless of sequence length!).

Exact parameter count math (default `MambaConfig`, `n_layers=12`):
    - Tied token embedding (4096 * 256)                 = 1,048,576
    - Per block (`d_model=256, d_inner=512, d_state=16, d_conv=4, dt_rank=16`):
        * RMSNorm scale (256)                           =       256
        * in_proj (256 -> 1024, no bias)                =   262,144
        * depthwise causal conv1d (512 * 4 + 512 bias)  =     2,560
        * x_proj (512 -> 16 + 2*16 = 48, no bias)       =    24,576
        * dt_proj (16 -> 512 + 512 bias)                =     8,704
        * A_log (512 * 16)                              =     8,192
        * D skip vector (512)                           =       512
        * out_proj (512 -> 256, no bias)                =   131,072
        * Block subtotal                                =   438,016
    - 12 blocks (12 * 438,016)                          = 5,256,192
    - Final RMSNorm                                     =       256
    - Total trainable parameters                        = 6,305,024 (~6.31M)
    - Non-trainable buffers                             =         0
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import keras
import numpy as np
from keras import layers, ops

from .models_keras import RMSNorm


@dataclass(frozen=True)
class MambaConfig:
    """Hyperparameters for the ~6.31M Selective SSM (Mamba-style) Haiku-SLM."""

    vocab_size: int = 4096
    seq_len: int = 64
    d_model: int = 256
    n_layers: int = 12
    expand: int = 2
    d_state: int = 16
    d_conv: int = 4
    dt_rank: int = 16
    dropout: float = 0.1
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_conv < 2:
            raise ValueError(f"d_conv must be >= 2, got {self.d_conv}.")
        if self.expand < 1:
            raise ValueError(f"expand must be >= 1, got {self.expand}.")
        if self.d_state < 1:
            raise ValueError(f"d_state must be >= 1, got {self.d_state}.")

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model


class MambaState:
    """Fixed-size O(1) recurrent inference state across all Mamba layers.

    For each layer `i`:
      - `conv_states[i]`: rolling history of shape `(B, d_conv - 1, d_inner)`
      - `ssm_states[i]`:  hidden SSM state of shape `(B, d_inner, d_state)`
    Unlike a Transformer KV-cache, these tensors **never grow** with sequence length.
    """

    def __init__(self, conv_states: list, ssm_states: list) -> None:
        self.conv_states = conv_states
        self.ssm_states = ssm_states

    @classmethod
    def zeros(cls, batch_size: int, cfg: MambaConfig) -> MambaState:
        conv_states = [
            ops.zeros((batch_size, cfg.d_conv - 1, cfg.d_inner), dtype="float32")
            for _ in range(cfg.n_layers)
        ]
        ssm_states = [
            ops.zeros((batch_size, cfg.d_inner, cfg.d_state), dtype="float32")
            for _ in range(cfg.n_layers)
        ]
        return cls(conv_states=conv_states, ssm_states=ssm_states)


class SelectiveSSM(layers.Layer):
    """Selective State Space Model block (Gu & Dao, 2023) in pure Keras 3 ops.

    Implements both:
      - `call(x, training)`: memory-safe `ops.scan` recurrence (~4 MB/layer carry).
      - `step(x_t, conv_state, ssm_state)`: exact `O(1)` recurrent step for decoding.
    """

    def __init__(self, cfg: MambaConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.d_inner = cfg.d_inner
        self.d_state = cfg.d_state
        self.d_conv = cfg.d_conv
        self.dt_rank = cfg.dt_rank

        init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.in_proj = layers.Dense(2 * self.d_inner, use_bias=False, kernel_initializer=init, name="in_proj")
        self.conv1d = layers.DepthwiseConv1D(
            kernel_size=self.d_conv,
            padding="valid",
            use_bias=True,
            depthwise_initializer=init,
            bias_initializer="zeros",
            name="conv1d",
        )
        self.x_proj = layers.Dense(
            self.dt_rank + 2 * self.d_state,
            use_bias=False,
            kernel_initializer=init,
            name="x_proj",
        )
        # Negative bias yields small initial step sizes dt -> long, stable memory.
        self.dt_proj = layers.Dense(
            self.d_inner,
            use_bias=True,
            kernel_initializer=init,
            bias_initializer=keras.initializers.Constant(-2.5),
            name="dt_proj",
        )
        self.out_proj = layers.Dense(cfg.d_model, use_bias=False, kernel_initializer=init, name="out_proj")
        self.dropout = layers.Dropout(cfg.dropout)

        # HiPPO-inspired geometric initialization: log([1, 2, ..., d_state]).
        a_init = np.broadcast_to(
            np.log(np.arange(1, self.d_state + 1, dtype=np.float32))[None, :],
            (self.d_inner, self.d_state),
        ).copy()
        self.A_log = self.add_weight(
            name="A_log",
            shape=(self.d_inner, self.d_state),
            dtype="float32",
            initializer=keras.initializers.Constant(a_init),
            trainable=True,
        )
        self.D = self.add_weight(
            name="D",
            shape=(self.d_inner,),
            dtype="float32",
            initializer="ones",
            trainable=True,
        )

    def _split_ssm_params(self, x_conv):
        """Project `x_conv` into selective `(dt, B, C)` parameters in float32."""
        ssm_params = ops.cast(self.x_proj(x_conv), "float32")
        dt_raw = ssm_params[..., : self.dt_rank]
        b_mat = ssm_params[..., self.dt_rank : self.dt_rank + self.d_state]
        c_mat = ssm_params[..., self.dt_rank + self.d_state :]
        dt = ops.softplus(ops.cast(self.dt_proj(dt_raw), "float32"))
        return dt, b_mat, c_mat

    def call(self, x, training: bool = False):
        """Forward pass: `[B, T, d_model]` -> `[B, T, d_model]` via memory-safe `ops.scan`."""
        xz = self.in_proj(x)
        x_branch = xz[..., : self.d_inner]
        z_gate = xz[..., self.d_inner :]

        # Strict left-padding guarantees token t only sees inputs <= t.
        x_padded = ops.pad(x_branch, [[0, 0], [self.d_conv - 1, 0], [0, 0]])
        x_conv = ops.silu(self.conv1d(x_padded))

        # Run selective discretization & scan in float32 for bf16 stability.
        # Discretize INSIDE `ops.scan` per timestep so we never allocate
        # `[B, T, d_inner, d_state]` tensors (~0.54 GB/layer at bs=128).
        x_conv_f32 = ops.cast(x_conv, "float32")
        dt, b_mat, c_mat = self._split_ssm_params(x_conv)
        a_mat = -ops.exp(ops.cast(self.A_log, "float32"))
        d_vec = ops.cast(self.D, "float32")

        xs = (
            ops.transpose(x_conv_f32, (1, 0, 2)),  # [T, B, d_inner]
            ops.transpose(dt, (1, 0, 2)),          # [T, B, d_inner]
            ops.transpose(b_mat, (1, 0, 2)),       # [T, B, d_state]
            ops.transpose(c_mat, (1, 0, 2)),       # [T, B, d_state]
        )
        batch_size = ops.shape(x)[0]
        h0 = ops.zeros((batch_size, self.d_inner, self.d_state), dtype="float32")

        def _scan_step(h, inp, a_m, d_v):
            x_t, dt_t, b_t, c_t = inp
            d_a = ops.exp(ops.expand_dims(dt_t, axis=-1) * ops.expand_dims(a_m, axis=0))
            d_b_x = ops.expand_dims(dt_t * x_t, axis=-1) * ops.expand_dims(b_t, axis=1)
            h_new = d_a * h + d_b_x
            y_t = ops.sum(h_new * ops.expand_dims(c_t, axis=1), axis=-1) + x_t * d_v
            return h_new, y_t

        if training and keras.backend.backend() == "jax":
            import jax

            def _run_scan_ckpt(h0_, xs_, a_m, d_v):
                def _step_inner(h, inp):
                    return _scan_step(h, inp, a_m, d_v)

                _step_ckpt = jax.checkpoint(
                    _step_inner,
                    policy=jax.checkpoint_policies.nothing_saveable,
                )
                return ops.scan(_step_ckpt, h0_, xs_)

            _run_scan_ckpt = jax.checkpoint(
                _run_scan_ckpt,
                policy=jax.checkpoint_policies.nothing_saveable,
            )
            _, ys = _run_scan_ckpt(h0, xs, a_mat, d_vec)
        else:
            def _step_plain(h, inp):
                return _scan_step(h, inp, a_mat, d_vec)

            _, ys = ops.scan(_step_plain, h0, xs)
        y = ops.transpose(ys, (1, 0, 2))  # [B, T, d_inner]

        y = ops.cast(y, x.dtype) * ops.silu(z_gate)
        return self.dropout(self.out_proj(y), training=training)

    def step(self, x_t, conv_state, ssm_state):
        """Exact single-token O(1) recurrent decode step.

        Args:
            x_t: Tensor `[B, d_model]`.
            conv_state: Float32 tensor `[B, d_conv - 1, d_inner]`.
            ssm_state: Float32 tensor `[B, d_inner, d_state]`.

        Returns:
            `(out_t [B, d_model], new_conv_state, new_ssm_state)`.
        """
        xz = self.in_proj(x_t)
        x_branch = xz[:, : self.d_inner]
        z_gate = xz[:, self.d_inner :]

        # Rolling causal conv window `[B, d_conv, d_inner]`.
        x_branch_f32 = ops.expand_dims(ops.cast(x_branch, "float32"), axis=1)
        conv_window = ops.concatenate([ops.cast(conv_state, "float32"), x_branch_f32], axis=1)
        new_conv_state = conv_window[:, 1:, :]

        # Reuse exact `kernel` `[d_conv, d_inner, 1]` and `bias` `[d_inner]`.
        kernel = ops.squeeze(ops.cast(self.conv1d.kernel, "float32"), axis=-1)
        bias = ops.cast(self.conv1d.bias, "float32")
        x_conv_f32 = ops.sum(conv_window * ops.expand_dims(kernel, axis=0), axis=1) + bias
        x_conv_f32 = ops.silu(x_conv_f32)
        x_conv = ops.cast(x_conv_f32, x_t.dtype)

        # Single-step selective SSM update in float32.
        dt, b_vec, c_vec = self._split_ssm_params(x_conv)
        a_mat = -ops.exp(ops.cast(self.A_log, "float32"))
        d_vec = ops.cast(self.D, "float32")

        d_a = ops.exp(ops.expand_dims(dt, axis=-1) * ops.expand_dims(a_mat, axis=0))
        d_b_x = ops.expand_dims(dt * x_conv_f32, axis=-1) * ops.expand_dims(b_vec, axis=1)
        new_ssm_state = d_a * ops.cast(ssm_state, "float32") + d_b_x

        y = ops.sum(new_ssm_state * ops.expand_dims(c_vec, axis=1), axis=-1) + x_conv_f32 * d_vec
        y = ops.cast(y, x_t.dtype) * ops.silu(z_gate)
        return self.out_proj(y), new_conv_state, new_ssm_state


class MambaBlock(layers.Layer):
    """Pre-Norm residual Mamba block: `x -> x + SelectiveSSM(RMSNorm(x))`."""

    def __init__(self, cfg: MambaConfig, **kwargs):
        super().__init__(**kwargs)
        self.norm = RMSNorm(eps=cfg.rms_norm_eps, name="norm")
        self.ssm = SelectiveSSM(cfg, name="ssm")

    def call(self, x, training: bool = False):
        return x + self.ssm(self.norm(x), training=training)

    def step(self, x_t, conv_state, ssm_state):
        delta, new_conv, new_ssm = self.ssm.step(self.norm(x_t), conv_state, ssm_state)
        return x_t + delta, new_conv, new_ssm


class HaikuMambaKeras(keras.Model):
    """Backend-agnostic Keras 3 Selective SSM (Mamba-style) SLM (~6.31M params)."""

    def __init__(self, cfg: MambaConfig, **kwargs):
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
        self.blocks = [MambaBlock(cfg, name=f"block_{i}") for i in range(cfg.n_layers)]
        self.final_norm = RMSNorm(eps=cfg.rms_norm_eps, name="final_norm")
        self.lm_head = (
            None
            if cfg.tie_word_embeddings
            else layers.Dense(cfg.vocab_size, use_bias=False, kernel_initializer=init, name="lm_head")
        )

    def _project_logits(self, x):
        if self.cfg.tie_word_embeddings:
            emb_w = ops.cast(self.token_emb.embeddings, x.dtype)
            return ops.cast(ops.matmul(x, ops.transpose(emb_w)), "float32")
        assert self.lm_head is not None
        return ops.cast(self.lm_head(x), "float32")

    def call(self, input_ids, training: bool = False):
        """Parallel forward pass: `input_ids` `[B, T]` -> logits `[B, T, vocab_size]`."""
        x = self.emb_dropout(self.token_emb(input_ids), training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.final_norm(x)
        return self._project_logits(x)

    def step(self, token_ids, state: MambaState):
        """Advance all layers by one token with O(1) memory.

        Args:
            token_ids: Integer tensor/array of shape `[B]`.
            state: Current `MambaState`.

        Returns:
            `(logits [B, vocab_size], new_state)`.
        """
        x_t = self.token_emb(token_ids)
        new_convs = []
        new_ssms = []
        for i, block in enumerate(self.blocks):
            x_t, nc, ns = block.step(x_t, state.conv_states[i], state.ssm_states[i])
            new_convs.append(nc)
            new_ssms.append(ns)
        x_t = self.final_norm(x_t)
        return self._project_logits(x_t), MambaState(new_convs, new_ssms)


def build_mamba_keras(cfg: MambaConfig | None = None) -> HaikuMambaKeras:
    """Instantiate and eagerly build `HaikuMambaKeras` so weights & param counts exist."""
    config = cfg or MambaConfig()
    model = HaikuMambaKeras(config, name="haiku_mamba_keras")
    dummy = ops.zeros((1, config.seq_len), dtype="int32")
    _ = model(dummy, training=False)
    return model


def count_parameters(model: keras.Model) -> int:
    """Return total parameter count for a built Keras 3 model."""
    return int(model.count_params())


def _sample_numpy(logits: np.ndarray, temperature: float, top_k: int, rng: np.random.Generator) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    scaled = logits / temperature
    if 0 < top_k < scaled.shape[0]:
        cutoff = np.partition(scaled, -top_k)[-top_k]
        scaled = np.where(scaled >= cutoff, scaled, -np.inf)
    scaled = scaled - np.max(scaled)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


def generate_mamba_recurrent(
    model: HaikuMambaKeras,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 40,
    eos_token_id: int | None = None,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> tuple[list[int], float]:
    """Autoregressive decoding using fixed-size `MambaState` (O(1) per token).

    Returns `(full_token_ids, elapsed_seconds)`.
    """
    rng = np.random.default_rng(seed)
    tokens = list(prompt_ids)
    state = MambaState.zeros(batch_size=1, cfg=model.cfg)

    t0 = time.perf_counter()
    logits = None
    for tok in prompt_ids:
        logits, state = model.step(np.asarray([tok], dtype=np.int32), state)

    assert logits is not None, "prompt_ids must be non-empty"
    for _ in range(max_new_tokens):
        logits_np = ops.convert_to_numpy(logits)[0].astype(np.float64)
        next_id = _sample_numpy(logits_np, temperature, top_k, rng)
        tokens.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
        logits, state = model.step(np.asarray([next_id], dtype=np.int32), state)

    elapsed = time.perf_counter() - t0
    return tokens, elapsed
