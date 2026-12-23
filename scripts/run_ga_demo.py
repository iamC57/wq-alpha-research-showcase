"""Minimal GA search driver.

The template below is a deliberately generic, textbook example (short-term price reversal
combined with a volume filter). It only shows how a TEMPLATE, a SPACE of genes and the
simulation SETTINGS are wired into `run_search`; it is not a research signal.

    uv run python scripts/run_ga_demo.py                                    # dry run, no API calls
    uv run python scripts/run_ga_demo.py --live --generations 3 --population 20 --check-top 2
"""
import os
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("WQ_ALPHA_DB_SUBDIR", f"AlphaDB_{Path(__file__).stem}_{uuid4().hex}")

from src.ga_search import run_search  # noqa: E402

TEMPLATE = """
rev = group_rank(-ts_delta(close, <w_rev>) / close, <grp>);
vol = group_rank(-ts_mean(volume, <w_vol>) / ts_mean(volume, 120), <grp>);
rev + <k_vol> * vol
"""

SPACE = {
    "<w_rev>": ["3", "5", "10"],
    "<w_vol>": ["5", "20"],
    "<k_vol>": ["0", "0.25", "0.5"],
    "<grp>": ["industry", "subindustry"],
    "<neutralization>": ["INDUSTRY", "SUBINDUSTRY"],
    "<decay>": ["2", "4", "8"],
    "<truncation>": ["0.05", "0.08"],
}

SETTINGS = {
    "instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000",
    "delay": 1, "decay": "<decay>", "neutralization": "<neutralization>",
    "truncation": "<truncation>", "pasteurization": "ON", "unitHandling": "VERIFY",
    "nanHandling": "ON", "language": "FASTEXPR", "visualization": False,
}


def idea_label(expr, gene):
    return f"rev{gene.get('<w_rev>')}+vol{gene.get('<k_vol>')}"


def main():
    run_search("demo", TEMPLATE, SPACE, SETTINGS, idea_label)


if __name__ == "__main__":
    main()
