"""Validate all Jupyter notebooks in `notebooks/` for Colab safety & hygiene.

Checks performed on every `.ipynb` file (zero GPU/third-party deps required):
    1. Valid JSON conforming to nbformat v4 (`cells`, `metadata`, `nbformat`).
    2. Unique cell IDs and clean cell types (`markdown` / `code`).
    3. Valid Python syntax (`ast.parse`) on every code cell (stripping Colab
       shell magics `!` and line magics `%` before parsing).
    4. Presence of required Colab compute-safety guardrails:
         - `SMOKE_TEST` config flag
         - Imports from `haiku_lab` (DRY boundary rule)
         - `runtime.unassign()` auto-disconnect cell
    5. Zero leaked credentials / hardcoded API keys (`hf_...`, `sk-...`,
       `AIza...`, hardcoded `HF_TOKEN = "..."` literals, etc.).

Run:
    python3 scripts/validate_notebooks.py
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"

# High-confidence secret token patterns (must NEVER appear in committed notebooks).
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI-style secret key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}\b")),
    ("Hardcoded token assignment", re.compile(r'(?:HF_TOKEN|WANDB_API_KEY|KAGGLE_KEY)\s*=\s*["\'][^"\']{12,}["\']')),
)


def _strip_colab_magics(source: str) -> str:
    """Replace `!shell` and `%magic` lines with indented `pass` for `ast.parse`."""
    cleaned: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass  # {stripped}")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def validate_notebook(path: Path) -> list[str]:
    """Return a list of error strings for one notebook (empty list = PASS)."""
    errors: list[str] = []
    try:
        raw_text = path.read_text(encoding="utf-8")
        nb = json.loads(raw_text)
    except Exception as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    # 1. Basic nbformat v4 structure.
    if nb.get("nbformat") != 4:
        errors.append(f"{path.name}: expected nbformat == 4, got {nb.get('nbformat')!r}")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        errors.append(f"{path.name}: missing or empty 'cells' list")
        return errors

    # 2. Cell integrity & Python AST syntax validation.
    seen_ids: set[str] = set()
    all_code_sources: list[str] = []
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        if ctype not in ("markdown", "code"):
            errors.append(f"{path.name} cell[{idx}]: invalid cell_type {ctype!r}")
            continue

        cid = cell.get("id")
        if not cid or cid in seen_ids:
            errors.append(f"{path.name} cell[{idx}]: missing or duplicate cell id {cid!r}")
        else:
            seen_ids.add(cid)

        src = "".join(cell.get("source", []))
        if not src.strip():
            errors.append(f"{path.name} cell[{idx}]: empty cell source")
            continue

        if ctype == "code":
            all_code_sources.append(src)
            try:
                ast.parse(_strip_colab_magics(src), filename=f"{path.name}:cell[{idx}]")
            except SyntaxError as exc:
                errors.append(f"{path.name} cell[{idx}]: SyntaxError at line {exc.lineno}: {exc.msg}")

    joined_code = "\n".join(all_code_sources)

    # 3. Required Colab guardrails & DRY imports.
    if "SMOKE_TEST" not in joined_code:
        errors.append(f"{path.name}: missing SMOKE_TEST guardrail in CONFIG")
    if "from haiku_lab" not in joined_code and "import haiku_lab" not in joined_code:
        errors.append(f"{path.name}: notebook does not import from shared `haiku_lab` package")
    if "runtime.unassign" not in joined_code:
        errors.append(f"{path.name}: missing optional runtime.unassign() auto-disconnect cell")

    # 4. Zero leaked secrets scan across full raw JSON text.
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(raw_text):
            errors.append(f"{path.name}: POTENTIAL SECRET DETECTED ({label})")

    return errors


def main() -> int:
    notebooks = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found in {NOTEBOOKS_DIR}")
        return 1

    all_errors: list[str] = []
    for nb_path in notebooks:
        errs = validate_notebook(nb_path)
        if errs:
            print(f"[FAIL] {nb_path.name}")
            for e in errs:
                print(f"   - {e}")
            all_errors.extend(errs)
        else:
            print(f"[PASS] {nb_path.name}")

    if all_errors:
        print(f"\nValidation failed with {len(all_errors)} issue(s).")
        return 1
    print(f"\nAll {len(notebooks)} notebooks passed structure, AST, guardrail, and secret checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
