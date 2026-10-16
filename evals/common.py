"""Shared helpers: ground truth access and report writing."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def save_report(name: str, title: str, sections: list[str]) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = RESULTS_DIR / f"{name}_{stamp}.md"
    path.write_text(f"# {title}\n\nRun at {stamp}\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"\nReport saved to {path}")
    return path
