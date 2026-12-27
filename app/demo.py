"""Interactive Gradio web UI with live per-line 5-7-5 syllable verification.

Launch locally (zero GPU weights required — defaults to deterministic mock mode):
    python app/demo.py

Optionally point at a trained checkpoint:
    - `torch_slm`: loads a saved `HaikuSLMTorch` `.pt` checkpoint + BPE `.json`
      tokenizer produced by Notebook 02.
    - `hf`: loads a Hugging Face causal LM / merged LoRA repo via `transformers`.

Architecture note:
    All UI helper functions (`format_syllable_breakdown`, `generate_haiku`,
    `render_badge_html`) are pure Python and import `haiku_lab.syllables` so
    `tests/test_demo.py` can validate formatting, escaping, and strict 5-7-5
    compliance without starting a web server.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any

# Ensure local `src/` layout is importable when invoked as `python app/demo.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haiku_lab.syllables import DEFAULT_TARGET, HaikuCheck, validate_haiku

# Verified 5-7-5 mock haiku bank keyed by topic substrings so the UI works
# instantly offline with zero GPU/checkpoint downloads.
MOCK_HAIKUS: dict[str, str] = {
    "autumn": "Soft rain taps the glass\nGold leaves drift down the wet street\nCold wind wakes the night",
    "rain": "Soft rain taps the glass\nGold leaves drift down the wet street\nCold wind wakes the night",
    "ocean": "Pale moon lights the tide\nSalt waves roll across dark sand\nStars drift on the foam",
    "moon": "Pale moon lights the tide\nSalt waves roll across dark sand\nStars drift on the foam",
    "coffee": "Warm steam curls up slow\nDark roast wakes the sleep-filled room\nDawn knocks on the pane",
    "snow": "White flakes touch the pine\nDeep hush wraps the frozen field\nBoot tracks fade by noon",
    "winter": "White flakes touch the pine\nDeep hush wraps the frozen field\nBoot tracks fade by noon",
    "spring": "Pink blooms drift and spin\nWarm breeze shakes the orchard branch\nSoft grass hides the frost",
    "blossom": "Pink blooms drift and spin\nWarm breeze shakes the orchard branch\nSoft grass hides the frost",
}
MOCK_FALLBACK_HAIKU = (
    "Still light holds the sky\n"
    "Soft winds pass through tall green pines\n"
    "Night falls calm and clear"
)

# Simple in-memory caches so repeated clicks don't reload model weights.
_TORCH_CACHE: dict[str, Any] = {}
_HF_CACHE: dict[str, Any] = {}


def render_badge_html(check: HaikuCheck) -> str:
    """Render an accessible green PASS / red FAIL HTML status badge."""
    if check.is_strict_575:
        bg, border, fg = "#dcfce7", "#16a34a", "#14532d"
        label = "PASS 5-7-5"
        detail = f"Exact match: {list(check.line_counts)}"
    else:
        bg, border, fg = "#fee2e2", "#dc2626", "#7f1d1d"
        label = "FAIL"
        detail = (
            f"Got {len(check.lines)} lines, counts={list(check.line_counts)} "
            f"(target {list(check.target)}, MAE={check.per_line_mae:.2f})"
        )

    # Always HTML-escape dynamic strings to guard against XSS in custom user text.
    return (
        f'<div role="status" style="display:inline-flex;align-items:center;gap:10px;'
        f'padding:10px 16px;border-radius:10px;background:{bg};'
        f'border:2px solid {border};color:{fg};font-family:system-ui,sans-serif;">'
        f'<strong style="font-size:1.05rem;">{html.escape(label)}</strong>'
        f'<span>{html.escape(detail)}</span></div>'
    )


def format_syllable_breakdown(
    text: str,
    target: tuple[int, int, int] = DEFAULT_TARGET,
) -> tuple[str, str, list[list[Any]]]:
    """Validate haiku text and format UI outputs for badge, note, and table.

    Returns:
        `(badge_html, word_breakdown_md, table_rows)` where each row is:
        `[line_num, line_text, actual_syllables, target_syllables, status_text]`.
    """
    check = validate_haiku(text, target=target)
    badge = render_badge_html(check)

    rows: list[list[Any]] = []
    max_lines = max(len(check.lines), len(target))
    for i in range(max_lines):
        line_text = check.lines[i] if i < len(check.lines) else "(missing line)"
        actual = check.line_counts[i] if i < len(check.line_counts) else 0
        tgt = target[i] if i < len(target) else 0
        ok = (i < len(target)) and (i < len(check.line_counts)) and (actual == tgt)
        status = "OK" if ok else f"off by {actual - tgt:+d}"
        # Keep column 3 uniformly `str` to match `datatype=["number", "str", "number", "str", "str"]`.
        rows.append([i + 1, line_text, actual, str(tgt) if i < len(target) else "-", status])

    # Build a readable per-word tooltip breakdown (`word(syll)` with `*` for OOV fallback).
    notes: list[str] = []
    for i, line_words in enumerate(check.word_breakdowns):
        formatted = " · ".join(
            f"{w}({c}{'' if in_cmu else '*'})" for w, c, in_cmu in line_words
        )
        notes.append(f"**L{i + 1}:** {formatted}")
    if check.oov_words:
        notes.append("*`*` indicates OOV heuristic fallback (word absent from CMUdict).*")
    breakdown_md = "\n\n".join(notes) if notes else "*No words detected.*"

    return badge, breakdown_md, rows


def _generate_mock(topic: str) -> str:
    """Return a deterministic verified 5-7-5 haiku matching keywords in `topic`."""
    lower = topic.lower()
    for keyword, poem in MOCK_HAIKUS.items():
        if keyword in lower:
            return poem
    return MOCK_FALLBACK_HAIKU


def _generate_torch_slm(
    ckpt_path: str,
    tokenizer_path: str,
    topic: str,
    temperature: float,
    seed: int,
) -> str:
    """Generate from a saved Notebook 02 PyTorch Haiku-SLM checkpoint."""
    import torch
    from tokenizers import Tokenizer

    from haiku_lab import BOS_HAIKU_TOKEN, EOS_HAIKU_TOKEN, TOPIC_TOKEN
    from haiku_lab.data import format_topic_prompt
    from haiku_lab.models_torch import TorchSLMConfig, build_torch_slm, generate_cached

    key = f"{ckpt_path}::{tokenizer_path}"
    if key not in _TORCH_CACHE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = TorchSLMConfig(**ckpt["cfg"])
        model = build_torch_slm(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        tok = Tokenizer.from_file(tokenizer_path)
        _TORCH_CACHE[key] = (model, tok, device)

    model, tok, device = _TORCH_CACHE[key]
    prompt_text = (
        format_topic_prompt(topic)
        if tok.token_to_id(TOPIC_TOKEN) is not None and topic.strip()
        else f"{BOS_HAIKU_TOKEN}\n"
    )
    prompt_ids = torch.tensor(
        [tok.encode(prompt_text).ids],
        dtype=torch.long,
        device=device,
    )
    eos_id = tok.token_to_id(EOS_HAIKU_TOKEN)
    out, _ = generate_cached(
        model,
        prompt_ids,
        max_new_tokens=40,
        eos_token_id=eos_id,
        temperature=temperature,
        top_k=40,
        seed=seed,
    )
    return tok.decode(out[0, prompt_ids.size(1) :].tolist(), skip_special_tokens=True).strip()


def _generate_hf(model_id: str, topic: str, temperature: float) -> str:
    """Generate from any Hugging Face causal LM / merged adapter repo."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in _HF_CACHE:
        tok = AutoTokenizer.from_pretrained(model_id, token=os.environ.get("HF_TOKEN"))
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            token=os.environ.get("HF_TOKEN"),
        )
        mdl.eval()
        _HF_CACHE[model_id] = (mdl, tok)

    mdl, tok = _HF_CACHE[model_id]
    sys_rule = "Respond ONLY with a strict 5-7-5 English haiku on three lines."
    user_req = f"Write a strict 5-7-5 haiku about {topic.strip() or 'nature'}."
    try:
        messages = [{"role": "system", "content": sys_rule}, {"role": "user", "content": user_req}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for chat templates (e.g. older Gemma variants) without a system role.
        messages = [{"role": "user", "content": f"{sys_rule}\n\n{user_req}"}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-4) if temperature > 0.0 else None,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    new_ids = out[0, inputs["input_ids"].shape[1] :]
    return tok.decode(new_ids, skip_special_tokens=True).strip()


def generate_haiku(
    topic: str,
    backend: str = "mock",
    temperature: float = 0.7,
    seed: int = 42,
    model_path: str = "",
    tokenizer_path: str = "",
) -> tuple[str, str, str, list[list[Any]]]:
    """Generate a haiku via the selected backend and run live 5-7-5 verification."""
    clean_topic = (topic or "").strip() or "autumn rain"
    if backend == "mock":
        haiku_text = _generate_mock(clean_topic)
    elif backend == "torch_slm":
        if not model_path or not tokenizer_path:
            raise ValueError("Provide both checkpoint path (.pt) and tokenizer path (.json) for torch_slm.")
        haiku_text = _generate_torch_slm(model_path, tokenizer_path, clean_topic, temperature, int(seed))
    elif backend == "hf":
        if not model_path:
            raise ValueError("Provide a Hugging Face repo ID or local path for the hf backend.")
        haiku_text = _generate_hf(model_path, clean_topic, temperature)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    badge_html, breakdown_md, rows = format_syllable_breakdown(haiku_text)
    return haiku_text, badge_html, breakdown_md, rows


def build_demo():
    """Construct the Gradio `Blocks` interface (imported lazily)."""
    import gradio as gr

    with gr.Blocks(title="haiku-lm-lab — Live 5-7-5 Haiku Verifier") as demo:
        gr.Markdown(
            "# `haiku-lm-lab` — Strict 5-7-5 Haiku Generator & Verifier\n"
            "Enter any topic to generate a haiku (defaults to **offline mock mode** so it runs "
            "without GPU weights), or switch to the **Verify Only** tab to audit any poem live "
            "using our deterministic CMUdict + OOV fallback syllable counter."
        )

        with gr.Tab("Generate & Verify"):
            with gr.Row():
                with gr.Column(scale=2):
                    topic_in = gr.Textbox(
                        label="Topic",
                        placeholder="e.g., autumn rain, ocean moon, morning coffee, winter snow...",
                        value="autumn rain",
                    )
                    backend_in = gr.Radio(
                        choices=["mock", "torch_slm", "hf"],
                        value="mock",
                        label="Model Backend",
                    )
                    with gr.Row():
                        temp_in = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature")
                        seed_in = gr.Number(value=42, precision=0, label="Seed")
                    with gr.Accordion("Checkpoint Settings (only for torch_slm / hf)", open=False):
                        model_path_in = gr.Textbox(
                            label="Checkpoint / HF Repo ID",
                            placeholder="outputs/nb02_pytorch/haiku_slm_torch.pt or org/model",
                        )
                        tok_path_in = gr.Textbox(
                            label="Tokenizer JSON (torch_slm only)",
                            placeholder="outputs/nb02_pytorch/haiku_bpe_4096.json",
                        )
                    gen_btn = gr.Button("Generate Haiku", variant="primary")
                    gr.Examples(
                        examples=[["autumn rain"], ["ocean moon"], ["morning coffee"], ["winter snow"], ["spring blossoms"]],
                        inputs=[topic_in],
                    )

                with gr.Column(scale=3):
                    haiku_out = gr.Textbox(label="Generated Haiku", lines=4)
                    badge_out = gr.HTML(label="5-7-5 Status")
                    table_out = gr.Dataframe(
                        headers=["Line", "Text", "Actual", "Target", "Status"],
                        datatype=["number", "str", "number", "str", "str"],
                        interactive=False,
                        label="Per-Line Syllable Audit",
                    )
                    words_out = gr.Markdown(label="Per-Word Syllable Breakdown")

            gen_btn.click(
                fn=generate_haiku,
                inputs=[topic_in, backend_in, temp_in, seed_in, model_path_in, tok_path_in],
                outputs=[haiku_out, badge_out, words_out, table_out],
            )

        with gr.Tab("Verify Only"):
            init_badge, init_words, init_rows = format_syllable_breakdown(MOCK_FALLBACK_HAIKU)
            custom_in = gr.Textbox(
                label="Paste any haiku (supports newlines or ' / ')",
                lines=4,
                value=MOCK_FALLBACK_HAIKU,
            )
            verify_btn = gr.Button("Check Syllables", variant="secondary")
            v_badge = gr.HTML(value=init_badge, label="5-7-5 Status")
            v_table = gr.Dataframe(
                value=init_rows,
                headers=["Line", "Text", "Actual", "Target", "Status"],
                datatype=["number", "str", "number", "str", "str"],
                interactive=False,
            )
            v_words = gr.Markdown(value=init_words, label="Per-Word Syllable Breakdown")

            verify_btn.click(
                fn=format_syllable_breakdown,
                inputs=[custom_in],
                outputs=[v_badge, v_words, v_table],
            )
            custom_in.change(
                fn=format_syllable_breakdown,
                inputs=[custom_in],
                outputs=[v_badge, v_words, v_table],
            )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
