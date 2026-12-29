"""haiku_lab: shared deterministic verifier, data pipeline, eval harness,
verifiable RL rewards, and ~6.4M-param scratch SLM architectures for strict
5-7-5 English haikus.

All four Colab notebooks and the Gradio demo import from this package so that
core rules (syllable counting, filtering, metrics, and rewards) stay DRY,
deterministic, and unit-testable on CPU.

Note on lazy imports:
    `models_keras` and `models_torch` are NOT imported at top level so that
    lightweight CPU environments (e.g., running the Gradio mock demo or testing
    `syllables.py` / `data.py` / `rewards.py`) never fail when neither PyTorch
    nor Keras is installed.
"""

from .syllables import (
    DEFAULT_TARGET,
    HaikuCheck,
    count_line_syllables,
    count_word_syllables,
    parse_haiku_lines,
    validate_haiku,
)
from .themes import THEME_PILLARS, THEME_TAXONOMY, ThemeSpec

# Special delimiters shared between the custom BPE tokenizer, data formatter,
# scratch SLM notebooks (01-04), and syllable parser/reward functions.
PAD_TOKEN = "<|pad|>"
BOS_HAIKU_TOKEN = "<|haiku|>"
EOS_HAIKU_TOKEN = "<|end|>"
UNK_TOKEN = "<|unk|>"
TOPIC_TOKEN = "<|topic|>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_HAIKU_TOKEN, EOS_HAIKU_TOKEN, UNK_TOKEN, TOPIC_TOKEN)

__all__ = [
    "DEFAULT_TARGET",
    "PAD_TOKEN",
    "BOS_HAIKU_TOKEN",
    "EOS_HAIKU_TOKEN",
    "UNK_TOKEN",
    "TOPIC_TOKEN",
    "SPECIAL_TOKENS",
    "THEME_PILLARS",
    "THEME_TAXONOMY",
    "ThemeSpec",
    "HaikuCheck",
    "count_word_syllables",
    "count_line_syllables",
    "parse_haiku_lines",
    "validate_haiku",
]

__version__ = "0.1.0"
