# AGENTS.md — Workspace Rules for `haiku-lm-lab`

This file defines always-on conventions, module boundaries, Colab compute-safety
guardrails, and verification commands for contributors and coding agents working
inside `haiku-lm-lab`.

## 1. Repository Layout & Module Boundaries

```text
haiku-lm-lab/
├── AGENTS.md                       # Always-on workspace rules (this file)
├── README.md                       # Portfolio showcase, architecture, CU budget
├── pyproject.toml                  # Package config (src/ layout), optional extras
├── .gitignore                      # Excludes secrets, checkpoints, caches, artifacts
├── .env.example                    # Placeholder secret names only (never real keys)
├── docs/
│   └── themes_taxonomy.md          # Full 100-theme ontology & per-theme rationales
├── src/haiku_lab/                  # Reusable, unit-testable Python library
│   ├── __init__.py                 # Public package exports
│   ├── syllables.py                # Deterministic syllable counter & 5-7-5 parser
│   ├── themes.py                   # 100-theme taxonomy, bge-base tagger & topic scorer
│   ├── data.py                     # Loaders, profanity/noise filters, dedup, multi-view
│   ├── rewards.py                  # Verifiable RL reward functions for TRL GRPO
│   ├── eval.py                     # Unified evaluation harness & telemetry
│   ├── run_io.py                   # Disconnect-resilient state, RunLogger, ckpt/resume
│   ├── models_keras.py             # ~6.59M Dense Transformer SLM in Keras 3 (JAX/Torch)
│   ├── models_mamba_keras.py       # ~6.31M Selective SSM (Mamba) SLM in Keras 3
│   ├── models_moe_keras.py         # ~6.61M active / 19.29M Sparse MoE SLM in Keras 3
│   └── models_torch.py             # ~6.59M Dense Transformer SLM in PyTorch + KV-cache
├── notebooks/                      # Self-contained Google Colab notebooks (DRY)
│   ├── 00_prepare_data.ipynb
│   ├── 01_haiku_slm_keras3.ipynb
│   ├── 02_haiku_slm_pytorch.ipynb
│   ├── 03_haiku_slm_mamba_keras3.ipynb
│   ├── 04_haiku_slm_moe_keras3.ipynb
│   ├── 05_gemma_lora_kerashub.ipynb
│   └── 06_llm_qlora_grpo_unsloth.ipynb
├── app/
│   └── demo.py                     # Gradio UI with live per-line syllable verifier
├── scripts/
│   └── validate_notebooks.py       # nbformat JSON, AST syntax, guardrail, secret scan
└── tests/                          # CPU-only pytest suite (no GPU required)
    ├── test_syllables.py
    ├── test_themes.py
    ├── test_data.py
    ├── test_rewards.py
    ├── test_eval.py
    ├── test_run_io.py
    ├── test_models.py
    ├── test_alt_models_keras.py
    └── test_demo.py
```

**Strict Boundary Rule:** Notebooks MUST import syllable counting, dataset
curation, evaluation metrics, reward functions, and scratch model definitions
from `src/haiku_lab/`. Never duplicate metric, parser, or reward logic inside a
notebook cell.

## 2. Domain Constraint

- **100% English Haiku focus.** Do NOT mix non-haiku corpora (no Shakespeare,
  sonnets, TinyStories, or general instruction datasets) into training splits.
- The only non-haiku text allowed is the tiny deterministic
  `FORGETTING_PROMPTS` suite in `src/haiku_lab/eval.py`, used strictly at
  evaluation time to detect catastrophic forgetting.

## 3. Strict Secrets Policy

- **Zero hardcoded credentials** anywhere in Python modules, notebooks,
  README examples, tests, or git history (`HF_TOKEN`, `KAGGLE_KEY`,
  `WANDB_API_KEY`, etc.).
- In **Google Colab**, load secrets via `google.colab.userdata.get("HF_TOKEN")`.
- Locally, read environment variables from an untracked `.env` file modeled on
  `.env.example`.

## 4. Colab Compute-Safety Conventions (200 Pro CU Budget)

Every notebook in `notebooks/` MUST follow these guardrails:

1. **Top `CONFIG` dictionary with `SMOKE_TEST` and `RESUME_MODE = "auto"`** —
   `"auto"` resumes from the latest checkpoint and skips completed stages whose
   artifacts exist on Drive; `"fresh"` wipes persisted state and restarts cleanly.
2. **Quiet cells + external Drive files (`run_io.RunLogger`)** — print only 1–3
   status lines + file paths per cell (`verbose=0` on `fit()`, quiet TRL logs).
   Write full logs, epoch/step history, samples, and summaries to Drive:
   `logs/run.log`, `training_state.json`, `history.jsonl`, `samples.md`,
   `samples.jsonl`, and `summary.md`. Do **NOT** upload raw logs or Markdown
   summaries to Hugging Face Hub (Drive only).
3. **`bfloat16` mixed precision** on L4/A100 (`mixed_bfloat16` in Keras 3,
   `torch.amp.autocast("cuda", dtype=torch.bfloat16)` in PyTorch).
4. **Pinned major library versions** in the install cell to reduce Colab breakage.
5. **Checkpoint saving & resuming** via Google Drive (`/content/drive/MyDrive/haiku-lm-lab`)
   with full optimizer/epoch/step state so disconnected sessions never lose progress.
6. **Auto-disconnect final cell** (gated by an explicit boolean flag):
   `from google.colab import runtime; runtime.unassign()`.

## 5. Commenting & Code Quality

- Prefer explicit, well-commented code that explains **why** (especially tensor
  shapes, masking semantics, numerical stability, and reward shaping) so
  learners and reviewers can follow every step directly in Colab.
- Keep local unit tests fast, deterministic, and CPU-compatible (`seed=42`).

## 6. Verification Commands

When running checks locally (optional — you may also run everything in Colab):

```bash
pytest -q
python3 scripts/validate_notebooks.py
ruff check src app tests scripts
```
