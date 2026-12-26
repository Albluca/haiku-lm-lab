# `haiku-lm-lab`

> **Small Language Model (SLM) pretraining from scratch** and **multi-framework LLM fine-tuning & RL alignment** for **strict 5-7-5 English haikus** — built for reproducible **Google Colab** execution and backed by a deterministic syllable verifier.

---

## Core Thesis: Why LLMs Struggle With 5-7-5 Haikus

Standard **Byte-Pair Encoding (BPE)** subword tokenizers slice English words by character frequency, *not* phonology. A single token can represent half a syllable or three syllables simultaneously, so base LLMs routinely fail strict **5-7-5** syllable counts zero-shot.

`haiku-lm-lab` measures that failure mode quantitatively on a held-out set of 200 unseen prompts (`davanstrien/haiku_prompts`) and solves it progressively across four Google Colab notebooks spanning **Keras 3**, **native PyTorch**, **KerasHub (JAX)**, and **Unsloth + Hugging Face TRL**:

1. **Notebook 01 — Keras 3 SLM from scratch (~6.59M):** Custom BPE tokenizer (`vocab_size=4096`, `seq_len=64`) + controlled **JAX vs. PyTorch backend throughput benchmark** on Colab L4 (`bfloat16`).
2. **Notebook 02 — Native PyTorch SLM from scratch (~6.59M):** Architectural twin (`RoPE`, `RMSNorm`, `SwiGLU`, `GQA`, `SDPA`) with `torch.compile`, gradient accumulation, and **KV-cache vs. uncached latency benchmark**.
3. **Notebook 03 — KerasHub Gemma 3 LoRA:** Fine-tune `google/gemma-3-1b-it` (configurable to `4b-it`) with JAX backend and `backbone.enable_lora(rank=16)` on strictly verified 5-7-5 pairs.
4. **Notebook 04 — Unsloth + HF TRL (`SFT → GRPO`, optional `DPO`):** Align `Gemma 3 (4B)` via 4-bit NF4 QLoRA (or `Qwen 3.5 (4B/9B)` via 16-bit LoRA — see compatibility note below) using verifiable RL rewards from `src/haiku_lab/rewards.py`, then export **4-bit GGUF (`q4_k_m`)**.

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
        DA["data.py\nfilter, audit, dedup,\ndeterministic splits"]
        R["rewards.py\nGRPO verifiable rewards"]
        E["eval.py\n5-7-5 rate, MAE, rep,\nforgetting, telemetry"]
        MK["models_keras.py\nKeras 3 SLM (~6.59M)\nJAX / PyTorch"]
        MT["models_torch.py\nPyTorch SLM (~6.59M)\nRoPE, RMSNorm, SwiGLU,\nGQA, KV-cache"]
    end

    subgraph NB["Google Colab Notebooks (SMOKE_TEST + Drive + Auto-Disconnect)"]
        N1["01_haiku_slm_keras3.ipynb\nL4 bf16: JAX vs Torch"]
        N2["02_haiku_slm_pytorch.ipynb\nL4 bf16: compile + KV-cache"]
        N3["03_gemma_lora_kerashub.ipynb\nL4: Gemma 3 LoRA (rank=16)"]
        N4["04_llm_qlora_grpo_unsloth.ipynb\nA100: QLoRA SFT + GRPO / DPO\n+ q4_k_m GGUF export"]
    end

    UI["app/demo.py\nGradio Live 5-7-5 Verifier"]

    D1 & D2 --> DA --> S
    D3 --> E
    D4 --> N4
    S --> R & E & UI
    MK --> N1
    MT --> N2
    DA & E --> N1 & N2 & N3 & N4
    R --> N4
    N3 & N4 -. "adapter / GGUF" .-> UI
```

---

## Open in Google Colab

| Notebook | Focus | GPU Target | Colab Link |
| --- | --- | --- | --- |
| `01_haiku_slm_keras3.ipynb` | ~6.59M SLM from scratch, JAX vs. Torch benchmark | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/01_haiku_slm_keras3.ipynb) |
| `02_haiku_slm_pytorch.ipynb` | ~6.59M SLM twin, `torch.compile`, KV-cache speedup | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/02_haiku_slm_pytorch.ipynb) |
| `03_gemma_lora_kerashub.ipynb` | Gemma 3 1B/4B LoRA (`rank=16`) via KerasHub + JAX | **L4 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/03_gemma_lora_kerashub.ipynb) |
| `04_llm_qlora_grpo_unsloth.ipynb` | QLoRA SFT → GRPO (optional DPO) → 4-bit GGUF | **A100 (`bf16`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albluca/haiku-lm-lab/blob/main/notebooks/04_llm_qlora_grpo_unsloth.ipynb) |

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

### B. Scratch ~6.59M Haiku-SLM Benchmarks (`L4 bfloat16`)

| Framework / Backend | Params | Best Val Loss ↓ | Train Tok/s ↑ | Strict 5-7-5 ↑ | KV-Cache Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keras 3 (`KERAS_BACKEND=jax`, NB01) | `6,590,720` | `TBD` | `TBD` | `TBD%` | — |
| Keras 3 (`KERAS_BACKEND=torch`, NB01 bench) | `6,590,720` | — | `TBD` | — | — |
| Native PyTorch (`torch.compile`, NB02) | `6,590,720` | `TBD` | `TBD` | `TBD%` | `TBDx` (`bs=1` / `16` / `64`) |

---

## Colab Pro Compute Unit (CU) Budget Guide (200 CU Total)

Every notebook defaults to **`SMOKE_TEST = True`** (tiny slice + ~10 steps) so you catch wiring issues on free CPU/T4 before spending L4/A100 units.

| Phase | GPU | Est. Wall Time | Est. CU Cost | Safety Guardrail |
| --- | --- | ---: | ---: | --- |
| Smoke tests (all 4 notebooks) | CPU / T4 | ~5–10 min | ~0–2 CU | `SMOKE_TEST = True` default |
| NB01 — Keras 3 SLM + backend bench | L4 (`bf16`) | ~10–15 min | ~2–4 CU | Subprocess isolation + Drive ckpt |
| NB02 — PyTorch SLM + KV-cache bench | L4 (`bf16`) | ~8–12 min | ~2–3 CU | Reuses NB01 tokenizer + Drive ckpt |
| NB03 — Gemma 3 1B LoRA (KerasHub) | L4 (`bf16`) | ~15–25 min | ~4–6 CU | Saves `.lora.h5` adapter only |
| NB04 — Gemma 3 4B QLoRA SFT + GRPO | A100 (`bf16`) | ~30–50 min | ~10–20 CU | `AUTO_DISCONNECT` cell + adapter ckpts |
| Optional Qwen 3.5 / DPO ablations | A100 (`bf16`) | ~45–90 min | ~15–35 CU | Reserve remaining ~130+ CU for sweeps |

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
