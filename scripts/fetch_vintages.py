"""Download every archived release of the model's revised series.

Needed once before ``build_features.py --vintages``. Takes about ten minutes,
nearly all of it NFCI and ANFCI, whose whole history is re-estimated weekly.
Files already downloaded are kept; ``--refresh`` replaces them.

    pip install -e ".[benchmarks]"      # openpyxl, for the Chicago Fed file
    python scripts/fetch_vintages.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from dotenv import load_dotenv
from loguru import logger

from src.data.vintages import save_all_releases
from src.utils.logging_config import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Download archived releases")
    parser.add_argument("--refresh", action="store_true",
                        help="Download again, to pick up newer releases")
    args = parser.parse_args()
    load_dotenv()
    setup_logging(level="INFO")
    api_key = os.environ.get("FRED_API_KEY", "")
    if not api_key:
        logger.error("FRED_API_KEY not set.")
        return 1
    with open("config/fred_series.yaml", encoding="utf-8") as fh:
        codes = [entry["code"] for entry in yaml.safe_load(fh)["series"]]
    missing = save_all_releases(codes, api_key, "data/vintages", args.refresh)
    print(f"No archive at all, left out of --vintages runs: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
