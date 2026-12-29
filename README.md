# `haiku-lm-lab`

> **Small Language Model (SLM) pretraining from scratch** and **multi-framework LLM fine-tuning & RL alignment** for **strict 5-7-5 English haikus** — built for reproducible **Google Colab** execution and backed by a deterministic syllable verifier.

---

## Core Thesis: Why LLMs Struggle With 5-7-5 Haikus

Standard **Byte-Pair Encoding (BPE)** subword tokenizers slice English words by character frequency, *not* phonology. A single token can represent half a syllable or three syllables simultaneously, so base LLMs routinely fail strict **5-7-5** syllable counts zero-shot.

`haiku-lm-lab` measures that failure mode quantitatively on a held-out set of 200 unseen prompts (`davanstrien/haiku_prompts`) and solves it progressively across **seven** Google Colab notebooks spanning **Keras 3**, **native PyTorch**, **KerasHub (JAX)**, and **Unsloth + Hugging Face TRL**:

0. **Notebook 00 — Prepare Data & Shared Tokenizer (CPU):** One-time download, profanity/noise filtering, topic tagging (`v2-topics`), deduplication, 90/5/5 splitting, and shared 4,096-token BPE tokenizer caching to Google Drive.
1. **Notebook 01 — Keras 3 Dense Transformer SLM (~6.59M):** Custom BPE tokenizer (`vocab_size=4096`, `seq_len=64`) + controlled **JAX vs. PyTorch backend throughput benchmark** on Colab L4 (`bfloat16`).
2. **Notebook 02 — Native PyTorch Dense Transformer SLM (~6.59M):** Architectural twin (`RoPE`, `RMSNorm`, `SwiGLU`, `GQA`, `SDPA`) with `torch.compile`, gradient accumulation, and **KV-cache vs. uncached latency benchmark**.
3. **Notebook 03 — KerasHub Gemma 3 LoRA:** Fine-tune `google/gemma-3-1b-it` (configurable to `4b-it`) with JAX backend and `backbone.enable_lora(rank=16)` on strictly verified 5-7-5 pairs.
4. **Notebook 04 — Unsloth + HF TRL (`SFT → GRPO`, optional `DPO`):** Align `Gemma 3 (4B)` via 4-bit NF4 QLoRA (or `Qwen 3.5 (4B/9B)` via 16-bit LoRA — see compatibility note below) using verifiable RL rewards from `src/haiku_lab/rewards.py`, then export **4-bit GGUF (`q4_k_m`)**.
5. **Notebook 05 — Keras 3 Selective SSM (`Mamba`-style) SLM (~6.31M):** Attention-free linear-time architecture (`DepthwiseConv1D` + memory-safe `ops.scan` recurrence + `O(1)` constant-memory recurrent decoding) benchmarked head-to-head against NB01/NB02 on the exact same `v2-topics` split.
6. **Notebook 06 — Keras 3 Sparse MoE Transformer SLM (~6.61M active / ~19.29M total):** Identical GQA+RoPE attention to NB01, swapping the dense FFN for **8 SwiGLU experts with Top-2 routing**, Switch auxiliary load-balancing loss, and per-layer routing entropy analysis.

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
        DA["data.py\nfilter, audit, topic tags,\ndedup, Drive caching"]
        R["rewards.py\nGRPO verifiable rewards"]
        E["eval.py\n5-7-5 rate, MAE, rep,\nforgetting, telemetry"]
        MK["models_keras.py\nDense Transformer (~6.59M)"]
        MM["models_mamba_keras.py\nSelective SSM / Mamba (~6.31M)"]
        ME["models_moe_keras.py\nSparse MoE (~6.61M active)"]
        MT["models_torch.py\nPyTorch Twin + KV-cache"]
    end

    subgraph NB["Google Colab Notebooks"]
        N0["00_prepare_data.ipynb\nCPU: cache + tokenizer"]
        N1["01_haiku_slm_keras3.ipynb\nL4 bf16: Dense JAX vs Torch"]
        N2["02_haiku_slm_pytorch.ipynb\nL4 bf16: compile + KV-cache"]
        N5["05_haiku_slm_mamba_keras3.ipynb\nL4 bf16: Selective SSM O(1)"]
        N6["06_haiku_slm_moe_keras3.ipynb\nL4 bf16: Top-2 of 8 MoE"]
        N3["03_gemma_lora_kerashub.ipynb\nL4: Gemma 3 LoRA (rank=16)"]
        N4["04_llm_qlora_grpo_unsloth.ipynb\nA100: QLoRA SFT + GRPO / DPO\n+ q4_k_m GGUF export"]
    end

    UI["app/demo.py\nGradio Live 5-7-5 Verifier"]

    D1 & D2 & D3 --> N0 --> DA --> S
    D4 --> N4
    S --> R & E & UI
    MK --> N1
    MT --> N2
    MM --> N5
    ME --> N6
    DA & E --> N1 & N2 & N5 & N6 & N3 & N4
    R --> N4
    N3 & N4 -. "adapter / GGUF" .-> UI
```

---

## Open in Google Colab

| Notebook | Focus | GPU Target | Colab Link |
| --- | --- | --- | --- |
| `00_prepare_data.ipynb` | One-time data curation (`v2-topics`), SFT cache, shared tokenizer | **CPU** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/00_prepare_data.ipynb) |
| `01_haiku_slm_keras3.ipynb` | ~6.59M Dense Transformer SLM, JAX vs. Torch benchmark | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/01_haiku_slm_keras3.ipynb) |
| `02_haiku_slm_pytorch.ipynb` | ~6.59M Dense Transformer twin, `torch.compile`, KV-cache speedup | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/02_haiku_slm_pytorch.ipynb) |
| `03_gemma_lora_kerashub.ipynb` | Gemma 3 1B/4B LoRA (`rank=16`) via KerasHub + JAX | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/03_gemma_lora_kerashub.ipynb) |
| `04_llm_qlora_grpo_unsloth.ipynb` | QLoRA SFT → GRPO (optional DPO) → 4-bit GGUF | **A100 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/04_llm_qlora_grpo_unsloth.ipynb) |
| `05_haiku_slm_mamba_keras3.ipynb` | ~6.31M Selective SSM (Mamba-style), `O(1)` recurrent decode | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/05_haiku_slm_mamba_keras3.ipynb) |
| `06_haiku_slm_moe_keras3.ipynb` | ~6.61M active / ~19.29M Sparse MoE (8 experts, Top-2) + routing audit | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/06_haiku_slm_moe_keras3.ipynb) |

> **Notebook 04 Model Note (`Gemma 3` vs. `Qwen 3.5`):**
> Default preset is `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` (4-bit NF4 QLoRA + GRPO + `q4_k_m` GGUF).
> Because Unsloth recommends *against* 4-bit QLoRA on dense Qwen 3.5 (`0.8B / 2B / 4B / 9B / 27B`), selecting `MODEL_PRESET="qwen3.5-4b-bf16"` or `"qwen3.5-9b-bf16"` automatically switches to **16-bit LoRA** on A100.

### Hugging Face Token (`HF_TOKEN`) Setup

`HF_TOKEN` is a **Hugging Face User Access Token** used to download gated Gemma 3 weights (required for Notebooks 03 & 04) and optionally push trained adapters or GGUF exports back to the Hub (`HF_PUSH = True`):

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (**Read** to download models, or **Write** if pushing artifacts).
2. Accept Google's Gemma 3 license on Hugging Face (e.g., [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) and [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it)).
3. **In Google Colab:** open the **Secrets (key icon)** panel in the left sidebar, add a secret named `HF_TOKEN`, paste your token, and enable **Notebook access**. Notebooks read it automatically via `google.colab.userdata.get("HF_TOKEN")`.
4. **Locally:** copy `.env.example` to `.env` (gitignored) and set `HF_TOKEN=...` there.

---

## Results Comparison Table (Template)

Populate these cells directly from the JSON reports written by each notebook (`eval_report_*.json` / `compare_reports()`):

### A. LLM Fine-Tuning & RL Alignment (200 Unseen Prompts)

| Model | Strict 5-7-5 ↑ | 3-Line Acc ↑ | MAE (3-line) ↓ | MAE (all) ↓ | Rep Line ↓ | Forgetting ↑ | Tok/s ↑ | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `gemma-3-1b-it` (NB03) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| KerasHub LoRA `r=16` `gemma-3-1b-it` (NB03) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Base `gemma-3-4b-it` (NB04) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT `gemma-3-4b-it` (NB04) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT + **GRPO** (NB04) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |
| Unsloth QLoRA SFT + **DPO** (NB04 toggle) | `TBD%` | `TBD%` | `TBD` | `TBD` | `TBD%` | `TBD%` | `TBD` | `TBD MB` |

### B. Scratch Haiku-SLM Architecture Comparison (`L4 bfloat16`, shared NB00 `v2-topics` cache)

| Architecture / Framework | Active / Total Params | Best Val Loss ↓ | Train Tok/s ↑ | Strict 5-7-5 ↑ | Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense Transformer — Keras 3 (`jax`, NB01) | `6.59M / 6.59M` | `TBD` | `TBD` | `TBD%` | — |
| Dense Transformer — Keras 3 (`torch`, NB01 bench) | `6.59M / 6.59M` | — | `TBD` | — | — |
| Dense Transformer — Native PyTorch (`torch.compile`, NB02) | `6.59M / 6.59M` | `TBD` | `TBD` | `TBD%` | `TBDx` (KV-cache) |
| Selective SSM (Mamba-style) — Keras 3 (`jax`, NB05) | `6.31M / 6.31M` | `TBD` | `TBD` | `TBD%` | `TBDx` (`O(1)` state) |
| Sparse MoE (8×, Top-2) — Keras 3 (`jax`, NB06) | `6.61M / 19.29M` | `TBD` | `TBD` | `TBD%` | — |

---

## Colab Pro Compute Unit (CU) Budget Guide (200 CU Total)

| Phase | GPU | Est. Wall Time | Est. CU Cost | Safety Guardrail |
| --- | --- | ---: | ---: | --- |
| NB00 — Data cache & shared tokenizer | CPU | ~2–5 min | ~0 CU | One-time Drive cache for NB01–06 |
| NB01 — Dense Transformer SLM (Keras 3) | L4 (`bf16`) | ~10–15 min | ~2–4 CU | Subprocess isolation + Drive ckpt |
| NB02 — Dense Transformer SLM (PyTorch) | L4 (`bf16`) | ~8–12 min | ~2–3 CU | Reuses NB00 cache + Drive ckpt |
| NB05 — Selective SSM / Mamba (Keras 3) | L4 (`bf16`) | ~12–20 min | ~3–5 CU | `O(1)` parity check + Drive ckpt |
| NB06 — Sparse MoE (8×, Top-2, Keras 3) | L4 (`bf16`) | ~12–20 min | ~3–5 CU | Routing entropy audit + Drive ckpt |
| NB03 — Gemma 3 1B LoRA (KerasHub) | L4 (`bf16`) | ~15–25 min | ~4–6 CU | Saves `.lora.h5` adapter only |
| NB04 — Gemma 3 4B QLoRA SFT + GRPO | A100 (`bf16`) | ~30–50 min | ~10–20 CU | `AUTO_DISCONNECT` cell + adapter ckpts |
| Optional Qwen 3.5 / DPO ablations | A100 (`bf16`) | ~45–90 min | ~15–35 CU | Reserve remaining ~110+ CU for sweeps |

---

## Datasets & Curation Policy

100% English haiku domain — **zero** Shakespeare, sonnets, or TinyStories mixed into training:

- **Pretraining (NB01–02):** `statworx/haiku` (~49k `" / "`-delimited rows, curated for profanity/slurs/`[Laugh]` annotations) + `taucris/haiku_333K` (~333k rows), cross-source deduplicated and formatted as `<|haiku|>\n...\n<|end|>`.
- **SFT (NB03–04):** Strictly verified 5-7-5 rows from `statworx/haiku` (`max_oov_words=0`, 100% CMUdict-verified targets) paired with `keywords` topic prompts.
- **Held-out Evaluation (200 unseen prompts):** `davanstrien/haiku_prompts` (`instructions` column), kept strictly disjoint from GRPO training prompts.
- **Optional DPO Comparison (NB04):** `davanstrien/haiku_dpo`, re-audited with `haiku_lab.syllables.validate_haiku` so every `chosen` haiku is strictly 5-7-5.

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
