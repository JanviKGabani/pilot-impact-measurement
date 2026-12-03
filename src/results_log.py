"""
Keep results.md up to date automatically.

Each step writes its own section between HTML-comment markers, so re-running a step replaces
its numbers instead of appending duplicates. Every number in results.md is produced by code.
"""
from __future__ import annotations

import json
import re

from . import config as C

HEADER = "# Results log\n\nEvery number below is written by the code (`python run_all.py`). Do not edit by hand.\n"


def update_section(key: str, markdown: str, top: bool = False, path=None) -> None:
    """Replace (or add) the block between <!-- BEGIN key --> and <!-- END key --> in results.md,
    or in another markdown file such as README.md when `path` is given."""
    path = path or C.RESULTS_MD
    text = path.read_text() if path.exists() else HEADER
    start, end = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
    block = f"{start}\n{markdown.strip()}\n{end}"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), flags=re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text)
    elif top:   # right after the header, before every step section
        text = HEADER + "\n" + block + "\n" + text[len(HEADER):] if text.startswith(HEADER) else block + "\n\n" + text
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text)


def save_key_numbers(step: str, numbers: dict) -> None:
    """Store a step's headline numbers in outputs/tables/key_numbers.json (one entry per step), so the
    executive summary (Step 10) reads numbers the code produced instead of anyone retyping them."""
    path = C.TABLE_DIR / "key_numbers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[step] = {k: (float(v) if hasattr(v, "dtype") else v) for k, v in numbers.items()}
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def df_to_md(df) -> str:
    """Markdown table without needing the optional 'tabulate' package."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)
