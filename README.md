# `haiku-lm-lab`

> **Small Language Model (SLM) pretraining from scratch** and **multi-framework LLM fine-tuning & RL alignment** for **strict 5-7-5 English haikus** — built for reproducible **Google Colab** execution and backed by a deterministic syllable verifier.

---

## Core Thesis: Why LLMs Struggle With 5-7-5 Haikus

Standard **Byte-Pair Encoding (BPE)** subword tokenizers slice English words by character frequency, *not* phonology. A single token can represent half a syllable or three syllables simultaneously, so base LLMs routinely fail strict **5-7-5** syllable counts zero-shot.

`haiku-lm-lab` measures that failure mode quantitatively on a held-out set of 200 unseen prompts (`davanstrien/haiku_prompts`) and solves it progressively across **seven** Google Colab notebooks spanning **Keras 3**, **native PyTorch**, **KerasHub (JAX)**, and **Unsloth + Hugging Face TRL**:

0. **Notebook 00 — Prepare Data, 100-Theme Tagging & Shared Tokenizer (L4 / CPU):** One-time download, profanity/noise filtering, deduplication, zero-leakage 90/5/5 splitting, **semantic multi-theme tagging** via `BAAI/bge-base-en-v1.5` (with automatic CPU lexical+IDF fallback; full guide: [`docs/themes_taxonomy.md`](docs/themes_taxonomy.md)), shared 4,096-token BPE tokenizer caching, and public HF Hub dataset publishing (`Albluca/haiku-multitheme`).
1. **Notebook 01 — Keras 3 Dense Transformer SLM (~6.59M):** Custom BPE tokenizer (`vocab_size=4096`, `seq_len=64`) + dynamic per-epoch multi-view sampling + controlled **JAX vs. PyTorch backend throughput benchmark** on Colab L4 (`bfloat16`).
2. **Notebook 02 — Native PyTorch Dense Transformer SLM (~6.59M):** Architectural twin (`RoPE`, `RMSNorm`, `SwiGLU`, `GQA`, `SDPA`) with `torch.compile`, dynamic per-epoch multi-view sampling, gradient accumulation, and **KV-cache vs. uncached latency benchmark**.
3. **Notebook 03 — Keras 3 Selective SSM (`Mamba`-style) SLM (~6.31M):** Attention-free linear-time architecture (`DepthwiseConv1D` + JAX gradient-checkpointed `ops.scan` recurrence: `13.38 GiB → ~6.98 GiB` at `bs=128` / `~3.49 GiB` at `bs=64` in `float32`, auto-capped on `< 18 GB` pre-Ampere GPUs like T4 + `O(1)` recurrent decoding) benchmarked head-to-head against NB01/NB02 on the exact same `v3-multitheme` split.
4. **Notebook 04 — Keras 3 Sparse MoE Transformer SLM (~6.61M active / ~19.29M total):** Identical GQA+RoPE attention to NB01, swapping the dense FFN for **8 SwiGLU experts with Top-2 routing**, Switch auxiliary load-balancing loss, and per-layer routing entropy analysis.
5. **Notebook 05 — KerasHub Gemma 3 LoRA:** Fine-tune `google/gemma-3-1b-it` (configurable to `4b-it`) with JAX backend and `backbone.enable_lora(rank=16)` on strictly verified 5-7-5 multi-theme pairs.
6. **Notebook 06 — Unsloth + HF TRL (`SFT → GRPO`, optional `DPO`):** Align `Gemma 3 (4B)` via 4-bit NF4 QLoRA (or `Qwen 3.5 (4B/9B)` via 16-bit LoRA — see compatibility note below) using 5 verifiable RL rewards from `src/haiku_lab/rewards.py` (including 3-line-gated semantic topic adherence), then export **4-bit GGUF (`q4_k_m`)**.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Data["Public Haiku Corpora (HF Hub)"]
        D1["taucris/haiku_333K"]
        D2["statworx/haiku"]
        D3["davanstrien/haiku_prompts (200 held-out)"]
        D4["davanstrien/haiku_dpo (optional)"]
    end

    subgraph Pkg["src/haiku_lab/ (Shared, DRY, CPU-Tested)"]
        S["syllables.py\ncmudict + OOV fallback\nstrict 5-7-5 parser"]
        TH["themes.py\n100-theme ontology\nbge-base + CPU fallback"]
        DA["data.py\nfilter, audit, multi-view,\ndedup, Drive caching"]
        R["rewards.py\n5 GRPO verifiable rewards"]
        E["eval.py\n5-7-5, MAE, Topic, rep,\nforgetting, telemetry"]
        IO["run_io.py\nRunLogger, resume state,\nfull-state ckpts"]
        MK["models_keras.py\nDense Transformer (~6.59M)"]
        MT["models_torch.py\nPyTorch Twin + KV-cache"]
        MM["models_mamba_keras.py\nSelective SSM / Mamba (~6.31M)"]
        ME["models_moe_keras.py\nSparse MoE (~6.61M active)"]
    end

    subgraph NB["Google Colab Notebooks"]
        N0["00_prepare_data.ipynb\nL4/CPU: v3-multitheme + tok"]
        N1["01_haiku_slm_keras3.ipynb\nL4 bf16: Dense JAX vs Torch"]
        N2["02_haiku_slm_pytorch.ipynb\nL4 bf16: compile + KV-cache"]
        N3["03_haiku_slm_mamba_keras3.ipynb\nL4 bf16: Selective SSM O(1)"]
        N4["04_haiku_slm_moe_keras3.ipynb\nL4 bf16: Top-2 of 8 MoE"]
        N5["05_gemma_lora_kerashub.ipynb\nL4: Gemma 3 LoRA (rank=16)"]
        N6["06_llm_qlora_grpo_unsloth.ipynb\nA100: QLoRA SFT + GRPO / DPO\n+ q4_k_m GGUF export"]
    end

    UI["app/demo.py\nGradio Live 5-7-5 Verifier"]

    D1 & D2 & D3 --> N0 --> DA --> S
    TH --> DA & E & R
    D4 --> N6
    S --> R & E & UI
    MK --> N1
    MT --> N2
    MM --> N3
    ME --> N4
    DA & E --> N1 & N2 & N3 & N4 & N5 & N6
    R --> N6
    N5 & N6 -. "adapter / GGUF" .-> UI
```

---

## Open in Google Colab

| Notebook | Focus | GPU Target | Colab Link |
| --- | --- | --- | --- |
| `00_prepare_data.ipynb` | One-time `v3-multitheme` curation (100 themes), SFT cache, tokenizer, HF publish | **L4** *(or CPU)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/00_prepare_data.ipynb) |
| `01_haiku_slm_keras3.ipynb` | ~6.59M Dense Transformer SLM, JAX vs. Torch benchmark | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/01_haiku_slm_keras3.ipynb) |
| `02_haiku_slm_pytorch.ipynb` | ~6.59M Dense Transformer twin, `torch.compile`, KV-cache speedup | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/02_haiku_slm_pytorch.ipynb) |
| `03_haiku_slm_mamba_keras3.ipynb` | ~6.31M Selective SSM (Mamba-style), `O(1)` recurrent decode | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/03_haiku_slm_mamba_keras3.ipynb) |
| `04_haiku_slm_moe_keras3.ipynb` | ~6.61M active / ~19.29M Sparse MoE (8 experts, Top-2) + routing audit | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/04_haiku_slm_moe_keras3.ipynb) |
| `05_gemma_lora_kerashub.ipynb` | Gemma 3 1B/4B LoRA (`rank=16`) via KerasHub + JAX | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/05_gemma_lora_kerashub.ipynb) |
| `06_llm_qlora_grpo_unsloth.ipynb` | QLoRA SFT → GRPO (optional DPO) → 4-bit GGUF | **A100 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/06_llm_qlora_grpo_unsloth.ipynb) |

> **Notebook 06 Model Note (`Gemma 3` vs. `Qwen 3.5`):**
> Default preset is `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` (4-bit NF4 QLoRA + GRPO + `q4_k_m` GGUF).
> Because Unsloth recommends *against* 4-bit QLoRA on dense Qwen 3.5 (`0.8B / 2B / 4B / 9B / 27B`), selecting `MODEL_PRESET="qwen3.5-4b-bf16"` or `"qwen3.5-9b-bf16"` automatically switches to **16-bit LoRA** on A100.

### Hugging Face Token (`HF_TOKEN`) Setup

`HF_TOKEN` is a **Hugging Face User Access Token** used to download gated Gemma 3 weights (required for Notebooks 05 & 06) and optionally push curated datasets, trained adapters, or GGUF exports back to the Hub (`HF_PUSH = True`):

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (**Read** to download models, or **Write** if pushing artifacts).
2. Accept Google's Gemma 3 license on Hugging Face (e.g., [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) and [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it)).
3. **In Google Colab:** open the **Secrets (key icon)** panel in the left sidebar, add a secret named `HF_TOKEN`, paste your token, and enable **Notebook access**. Notebooks read it automatically via `google.colab.userdata.get("HF_TOKEN")`.
4. **Locally:** copy `.env.example` to `.env` (gitignored) and set `HF_TOKEN=...` there.

---

## Results Comparison Table (Template)

Populate these cells directly from the JSON reports written by each notebook (`eval_report_*.json` / `compare_reports()`):

### A. Scratch Haiku-SLM Architecture Comparison (`L4 bfloat16`, shared NB00 `v3-multitheme` cache)

| Architecture / Framework | Active / Total Params | Best Val Loss ↓ | Train Tok/s ↑ | Strict 5-7-5 ↑ | Topic ↑ | Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense Transformer — Keras 3 (`jax`, NB01) | `6.59M / 6.59M` | `0.7385*` | `268.4k (90.8k eff.)` | `92.5%` | `0.620` | — |
| Dense Transformer — Keras 3 (`torch`, NB01 bench) | `6.59M / 6.59M` | — | `88.6k` | — | — | — |
| Dense Transformer — Native PyTorch (`torch.compile`, NB02) | `6.59M / 6.59M` | `1.8409*` | `97.9k (eff.)` | `93.0%` | `0.611` | `1.04x` (KV-cache) |
| Selective SSM (Mamba-style) — Keras 3 (`jax`, NB03) | `6.31M / 6.31M` | `TBD` | `TBD` | `TBD%` | `TBD` | `TBDx` (`O(1)` state) |
| Sparse MoE (8×, Top-2) — Keras 3 (`jax`, NB04) | `6.61M / 19.29M` | `TBD` | `TBD` | `TBD%` | `TBD` | — |

> *\*Notes on Table A:*
> - **Loss averaging:** Keras `sample_weight` averages cross-entropy across all `64` padded positions (`0.7385 × 64/25.5 ≈ 1.85` nats/real-token), matching PyTorch `ignore_index=-100` (`1.8409`) 1:1.
> - **KV-cache at short context:** For 6.6M params and `T ≤ 64`, L4 is kernel-launch bound so KV-cache yields `1.04×` speedup (`110.0 tok/s`, `207 MB` peak VRAM) with exact greedy token parity verified.

### B. LLM Fine-Tuning & RL Alignment (200 Unseen Prompts)

| Model | Strict 5-7-5 ↑ | 3-Line Acc ↑ | MAE (3-line) ↓ | MAE (all) ↓ | Topic ↑ | Rep Line ↓ | Forgetting ↑ | Tok/s ↑ | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `gemma-3-1b-it` (NB05) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| KerasHub LoRA `r=16` `gemma-3-1b-it` (NB05) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Base `gemma-3-4b-it` (NB06) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT `gemma-3-4b-it` (NB06) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT + **GRPO** (NB06) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT + **DPO** (NB06 toggle) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |

---

## Colab Pro Compute Unit (CU) Budget Guide (200 CU Total)

| Phase | GPU | Est. Wall Time | Est. CU Cost | Safety Guardrail |
| --- | --- | ---: | ---: | --- |
| NB00 — `v3-multitheme` cache, 100-theme tagger & tokenizer | L4 *(or CPU)* | ~3–4 min | ~0.5 CU | One-time Drive cache + HF dataset |
| NB01 — Dense Transformer SLM (Keras 3) | L4 (`bf16`) | ~10–15 min | ~2–4 CU | Subprocess isolation + Drive ckpt |
| NB02 — Dense Transformer SLM (PyTorch) | L4 (`bf16`) | ~8–12 min | ~2–3 CU | Reuses NB00 cache + Drive ckpt |
| NB03 — Selective SSM / Mamba (Keras 3) | L4 (`bf16`) | ~12–20 min | ~3–5 CU | `O(1)` parity check + Drive ckpt |
| NB04 — Sparse MoE (8×, Top-2, Keras 3) | L4 (`bf16`) | ~12–20 min | ~3–5 CU | Routing entropy audit + Drive ckpt |
| NB05 — Gemma 3 1B LoRA (KerasHub) | L4 (`bf16`) | ~15–25 min | ~4–6 CU | Saves `.lora.h5` adapter only |
| NB06 — Gemma 3 4B QLoRA SFT + GRPO | A100 (`bf16`) | ~30–50 min | ~10–20 CU | `AUTO_DISCONNECT` cell + adapter ckpts |
| Optional Qwen 3.5 / DPO ablations | A100 (`bf16`) | ~45–90 min | ~15–35 CU | Reserve remaining ~110+ CU for sweeps |

---

## Datasets, 100-Theme Taxonomy & Curation Policy

100% English haiku domain — **zero** Shakespeare, sonnets, or TinyStories mixed into training:

- **Pretraining (NB01–04):** `statworx/haiku` (~49k `" / "`-delimited rows, cleaned for profanity/slurs/`[Laugh]`) + `taucris/haiku_333K` (~333k rows), cross-source deduplicated **before** splitting (`334,173` train / `18,565` val / `18,566` test).
- **100-Theme Semantic Enrichment (`v3-multitheme`):** Rather than spending ~6–40 CU running a 4B generative LLM over 371k rows (or relying solely on literal longest words, which teaches a copy-shortcut), NB00 encodes every haiku against **100 curated themes (10 pillars × 10 themes)** using `BAAI/bge-base-en-v1.5` (`109M`, ~3–4 min / ~0.5 CU on L4) with adaptive Top-1..3 assignment and training-split-only corpus-IDF keywords. See [`docs/themes_taxonomy.md`](docs/themes_taxonomy.md) for every theme's selection rationale.
- **Dynamic Multi-View Training (NB01–04):** Per-epoch sampling (`45%` single semantic theme, `25%` two-theme pair, `15%` concrete keyword, `15%` unconditional dropout) adds `+0%` extra GPU steps while preserving older `v2-topics` Drive caches for ablations.
- **SFT (NB05–06):** Strictly verified 5-7-5 rows from `statworx/haiku` (`max_oov_words=0`, 100% CMUdict-verified targets) paired with varied single- and two-theme prompts.
- **Held-out Evaluation (200 unseen prompts):** `davanstrien/haiku_prompts` (`instructions` column), kept strictly disjoint from GRPO training prompts.
- **Optional DPO Comparison (NB06):** `davanstrien/haiku_dpo`, re-audited with `haiku_lab.syllables.validate_haiku` so every `chosen` haiku is strictly 5-7-5.
- **Published Dataset Artifact:** [`Albluca/haiku-multitheme`](https://huggingface.co/datasets/Albluca/haiku-multitheme) (published automatically from NB00 when `HF_PUSH=True` and `SMOKE_TEST=False`).

---

## Disconnect-Resilient Checkpointing & External Drive Logging

All seven notebooks share [`src/haiku_lab/run_io.py`](src/haiku_lab/run_io.py) to survive Colab tab disconnects and runtime preemptions cleanly:

- **`RESUME_MODE = "auto"` (default):** Resumes from the latest saved epoch/step checkpoint (including full `AdamW` optimizer state in Keras 3 and `global_step` cosine LR state in PyTorch) and skips already-completed stages whose required artifacts exist on Drive. Set `RESUME_MODE = "fresh"` to wipe state and restart cleanly.
- **Quiet cells + external Drive files (`RUN_DIR`):** Cells print only 1–3 concise status lines plus Drive paths (`verbose=0` on `fit()`, quiet TRL logs). Full outputs are flushed continuously to Google Drive:
  - `logs/run.log` — timestamped, append-only execution log
  - `training_state.json` — atomic epoch/step counters and completed-stage registry
  - `history.jsonl` — per-epoch/step metric records
  - `samples.md` & `samples.jsonl` — full generated haikus with per-line syllable checks
  - `summary.md` — concise run summary, comparison tables, and artifact paths
- **NB03 Mamba memory guard:** `SelectiveSSM.call` wraps `ops.scan` with `jax.checkpoint` (`nothing_saveable`) during JAX training (`13.38 GiB → ~6.98 GiB` at `bs=128`, `~3.49 GiB` at `bs=64` in `float32`) and auto-caps `BATCH_SIZE` to `64` on `< 18 GB` pre-Ampere GPUs (e.g., T4).
- **HF Hub hygiene:** Raw logs, `history.jsonl`, `samples.*`, `summary.md`, and `latest_optimizer.npz` stay on Drive only; optional Hugging Face Hub uploads include only model weights, configs, tokenizer, benchmark JSON, and eval JSON.

---

## Local Quickstart (CPU)

```bash
# 1. Install editable package with dev + Gradio extras
pip install -e ".[dev,app,torch,keras]"

# 2. Copy secret template (never commit .env!)
cp .env.example .env

# 3. Run CPU unit tests, notebook hygiene validator, and linter
pytest -v
python3 scripts/validate_notebooks.py
ruff check src app tests scripts

# 4. Launch the Gradio live 5-7-5 verifier (offline mock mode by default)
python app/demo.py
```
