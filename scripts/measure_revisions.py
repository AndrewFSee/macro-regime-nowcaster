"""How much of the measured performance comes from data revisions?

Scores three walk-forward panels on the same months:

* **original**  every series as first known at each month-end
* **revised**   the same series and observation dates, with today's figures
* **published** the panel behind the README, which also has series whose
  original releases were never archived

Original against revised isolates revisions. Revised against published
shows what the missing series cost.

The questions were fixed before any result was seen: original against
revised for the ensemble and for CFNAI, and the ensemble against CFNAI on
original data. Only three recessions fall in the span, so this can size the
effect of revisions but not settle small differences.

    python scripts/fetch_vintages.py
    python scripts/build_features.py --vintages --start 2001-03-31 \\
        --output data/features.original.csv
    python scripts/build_features.py --vintages --vintage-values revised \\
        --start 2001-03-31 --output data/features.revised.csv
    python scripts/measure_revisions.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from scripts.measure_recession import SIGNALS
from src.evaluation.horizon_curve import _label_blocks
from src.evaluation.paired_bootstrap import paired_block_bootstrap
from src.models.regime_backtest import (
    brier_score,
    get_nber_recession_indicator,
    roc_auc,
)

ENSEMBLE, CFNAI = "p_recession", "signal_cfnai"


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the effect of revisions")
    parser.add_argument("--original", default="data/features.original.csv")
    parser.add_argument("--revised", default="data/features.revised.csv")
    parser.add_argument("--published", default="data/features.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    panels = {
        name: pd.read_csv(getattr(args, name), index_col=0, parse_dates=True)
        for name in ("original", "revised", "published")
    }
    months = panels["original"].index
    for panel in panels.values():
        months = months.intersection(panel.index)
    nber = get_nber_recession_indicator(
        start=str(months[0].date()), end=str(months[-1].date())
    )
    months = months.intersection(nber.index)
    y = nber.loc[months].astype(int).to_numpy()
    blocks = _label_blocks(pd.Series(y, index=months))

    print(f"{months[0]:%Y-%m} to {months[-1]:%Y-%m}: {len(months)} months, "
          f"{y.sum()} in recession (base rate {y.mean():.1%}, constant "
          f"forecast Brier {brier_score(y, np.full(len(y), y.mean())):.4f})\n")

    def score(panel: str, column: str) -> np.ndarray:
        return panels[panel].loc[months, column].to_numpy(dtype=float)

    print(f"{'':24s}" + "".join(f"{name:>20s}" for name in panels))
    print(f"{'':24s}" + f"{'AUC':>10s}{'Brier':>10s}" * len(panels))
    for label, column in SIGNALS:
        cells = "".join(
            f"{roc_auc(y, score(p, column)):10.3f}"
            f"{brier_score(y, score(p, column)):10.4f}" for p in panels
        )
        print(f"{label:24s}{cells}")

    print("\nAt the fixed 0.5 threshold: recession months caught / false alarms")
    for label, column in SIGNALS:
        cells = ""
        for p in panels:
            on = score(p, column) >= 0.5
            cells += f"{f'{on[y == 1].sum()} of {y.sum()} / {on[y == 0].sum()}':>20s}"
        print(f"{label:24s}{cells}")

    print(f"\nPaired block bootstrap over {len(blocks)} runs")
    for title, a, b in (
        ("Ensemble, original - revised",
         score("original", ENSEMBLE), score("revised", ENSEMBLE)),
        ("CFNAI, original - revised",
         score("original", CFNAI), score("revised", CFNAI)),
        ("Ensemble - CFNAI, both original",
         score("original", ENSEMBLE), score("original", CFNAI)),
    ):
        for name, metric in (("AUC", roc_auc), ("Brier", brier_score)):
            d = paired_block_bootstrap(
                y, a, b, blocks, metric, n_boot=args.n_boot, seed=args.seed
            )
            print(f"  {title:32s} {name:5s} {d.point:+.4f}  "
                  f"95% CI [{d.lo:+.4f}, {d.hi:+.4f}]")

    gap = np.abs(score("original", ENSEMBLE) - score("revised", ENSEMBLE))
    worst = np.argsort(gap)[::-1][:5]
    print(f"\nEnsemble, original against revised: mean gap {gap.mean():.3f}; "
          f"largest in " + ", ".join(
              f"{months[i]:%Y-%m} ({score('original', ENSEMBLE)[i]:.2f} vs "
              f"{score('revised', ENSEMBLE)[i]:.2f})" for i in worst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
