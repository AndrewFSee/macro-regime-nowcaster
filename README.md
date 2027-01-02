# 📊 Macro Regime Nowcaster

> Real-time economic regime detection combining Dynamic Factor Models, Kalman filtering, Markov-switching models, and ensemble recession probability — with an LLM-powered narrative agent and interactive Streamlit dashboard.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Regime Probabilities](docs/images/regime_probabilities.png)

---

## Overview

This project implements a **real-time macroeconomic regime nowcaster** that ingests 75 economic indicators from the Federal Reserve (FRED), extracts latent factors using a mixed-frequency state-space model, and classifies the current economic regime as **expansion** or **recession** using a weighted ensemble of four signals.

### Key Features

- **Mixed-Frequency Dynamic Factor Model** — EM algorithm + Kalman filter extracts 5 interpretable latent factors from 75 noisy macro series (daily, weekly, monthly, quarterly) via Mariano–Murasawa cumulator, with varimax rotation for factor identification
- **Ensemble Recession Detection** — Weighted combination of a CFNAI threshold, a supervised probit, the Sahm rule and a Markov-switching model. The weights are set from measured out-of-sample performance, not judgement, and two of the four currently measure to zero — the components are correlated rather than independent, so adding them costs more in variance than they contribute
- **Estrella–Mishkin Yield-Curve Probit** — Canonical NY Fed specification (12-month-ahead recession on T10Y3M) available as a standalone baseline
- **Look-Ahead-Free Pipeline** — Expanding-window standardization, Kalman-filtered (not smoothed) factors *and* Hamilton-filtered (not Kim-smoothed) regime probabilities, ragged-edge masking with per-series publication lags, and NBER labels restricted to turning points that had actually been announced
- **Point-in-Time Feature Generation** — `walk_forward` refits the model once per as-of date and keeps only the final row, so a feature table for a downstream model contains only values that were computable at the time; `assert_point_in_time()` enforces it
- **Original-Release Data** — `build_features.py --vintages` rebuilds history from 2001 with every series as first published, so later revisions never reach the model
- **OLS-Calibrated GDP Nowcast** — Factor-augmented GDP prediction against actual GDPC1 growth, with the target quarter held out and a predictive (not residual) confidence interval
- **LLM Narrative Agent** — GPT-powered macro analyst that synthesizes quantitative signals with scraped Federal Reserve communications (FOMC minutes, Beige Book, speeches)
- **Interactive Streamlit Dashboard** — Full visualization suite with regime probabilities, factor dynamics, allocation weights, and one-click narrative generation
- **Regression-tested against its own failure modes** — prefix-invariance at both the pipeline and model layers, unit contracts on threshold signals, regime-orientation checks, and statistical recovery tests against simulated ground truth

---

### What it does, measured

Everything below is from a **717-point monthly walk-forward** (1967 to September
2026, eight recessions), refitting at each date and reading only that fit's
final row. Details in [Measured Real-Time Performance](#measured-real-time-performance)
and [Is It Useful Downstream?](#is-it-useful-downstream)

| | |
|---|---|
| Recession detection, real-time | AUC **0.936**, Brier **0.0625** — best-calibrated signal in the project |
| …against CFNAI alone | AUC 0.891, Brier 0.0754 |
| Against CFNAI, full sample | ahead on both (+0.045 AUC, 17% better Brier) — **neither significant** |
| Against CFNAI, since 1990 | **no edge**: CFNAI level or fractionally ahead |
| Forecasting 12 months out | AUC 0.526 — **chance**; the probit alone reaches 0.590 |
| Against professional forecasters (SPF) | **ahead, significantly** in 3 of 4 scenarios; blending the two adds nothing |
| Predicting forward equity returns | **no skill** (negative R² everywhere) |
| Predicting forward volatility | **a hypothesis only** — CFNAI ranks 3–6 month volatility (IC +0.24), but not beyond what selecting it from ~90 cells could produce |
| Predicting forward drawdown | **no skill** (negative R² everywhere) |
| COVID, in real time | **caught late** — no warning in February or March 2020, 97% at the end of April, the recession's last month |

**Read this before building on it.** The ensemble is a well-calibrated
recession detector that beats professional forecasters at the current horizon.
It has **not** been shown to beat the free CFNAI index it partly consumes: ahead
over the full sample but not significantly, and since 1990 no better at all —
its whole measured edge comes from before 1990. It is a coincident detector, not
a forecaster: at twelve months it is at chance, and it caught COVID only in the
recession's last month, with no warning beforehand. On equity targets
under purged cross-validation it shows **no skill on returns or
drawdown**, and the one volatility candidate is a hypothesis, not a finding. Its defensible value is a well-calibrated recession
probability, an interpretable decomposition of 75 series into factors that are
*checked* to mean what they are named, and a point-in-time feature generator
tested not to leak. The harness that establishes all of this is in the
repository, and reproducing any number is one command.

**These figures replaced stronger ones, twice.** In September 2026 this table
read AUC 0.951, a significant edge over CFNAI and a volatility IC of +0.16; all
came from a factor model whose EM diverged on long windows. After that fix it
still read a significant edge over CFNAI — measured against a CFNAI that, for
1967–1979, was a constant 0.5 because a never-expiring cache held only post-1980
data. Each correction made the ensemble look worse, and both are recorded in
[the audit](#correctness-audit).

---

## Dashboard

The Streamlit dashboard provides real-time visualization of all model outputs:

![Dashboard Banner](docs/images/dashboard_banner.png)

### Ensemble Signal Decomposition

Four recession signals are combined with weights set by measured performance.
Two of them currently carry zero weight — they are computed, reported and
plotted, but do not enter the headline probability:

![Ensemble Breakdown](docs/images/ensemble_breakdown.png)

| Signal | Weight | Method |
|--------|--------|--------|
| **Probit** | 0.50 | Supervised model trained on NBER recession dates with lagged yield curve & credit spreads (class-balanced) |
| **CFNAI** | 0.50 | Chicago Fed MA3 < −0.7 convention (logistic-smoothed) |
| **RSM** | 0.00 | Hamilton (1989) Markov-switching on the *cyclical* DFM factor (`real_activity`) |
| **Sahm** | 0.00 | Sahm rule — 3-month MA unemployment minus 12-month min (logistic-smoothed) |

The live values are `Nowcaster.DEFAULT_WEIGHTS`; per-horizon overrides are in
`Nowcaster.HORIZON_WEIGHTS`.

### Latent Factor Dynamics

Five interpretable factors extracted via PCA + EM + varimax rotation. Names are assigned by *loading evidence* rather than column position — varimax does not preserve ordering — and signs are fixed by a loading-sum convention so the factor orientation is reproducible across runs:

![Latent Factors](docs/images/latent_factors.png)

### Historical Regime Classification

Continuous regime probability mapped against NBER recession dates:

![Regime Timeline](docs/images/regime_timeline.png)

---

## Architecture

![Architecture](docs/images/architecture.png)

```
FRED API (75 series, daily/weekly/monthly/quarterly)
    │
    ▼
DataPipeline ── mixed-freq align, transform, expanding standardize, ragged-edge mask
    │                                          │
    │                                          └──► raw_levels_ (UNRATE, CFNAI)
    ▼                                               kept in published units for
DynamicFactorModel (EM + Kalman)                    the threshold signals below
    │  5 latent factors, Mariano–Murasawa cumulator, varimax rotation,
    │  names by loading evidence, filtered output (no look-ahead)
    │
    ├──► Markov-Switching RSM     (wt: 0.00)  ◄── cyclical factor only
    ├──► Recession Probit         (wt: 0.50)  ◄── NBER dates (announcement-lagged),
    │                                             yield curve, credit spreads
    ├──► CFNAI Signal             (wt: 0.50)  ◄── raw CFNAI level
    ├──► Sahm Rule                (wt: 0.00)  ◄── raw unemployment level
    │
    ▼
Ensemble P(Recession) + GDP Nowcast
    │
    ├──► RegimeAllocator ── conditional asset weights (net of transaction costs)
    ├──► Streamlit Dashboard ── interactive visualization
    ├──► NarrativeAgent (GPT) + FedScraper ── macro narrative
    └──► walk_forward ── point-in-time feature panel for downstream models
             (one refit per as-of date; only the final row is kept)
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/AndrewFSee/macro-regime-nowcaster.git
cd macro-regime-nowcaster
pip install -e ".[dev]"
```

### 2. Set API keys

```bash
cp .env.example .env
# Edit .env and add:
#   FRED_API_KEY=your_key_here       (required — free at https://fred.stlouisfed.org/docs/api/api_key.html)
#   OPENAI_API_KEY=your_key_here     (optional — enables LLM narrative generation)
```

### 3. Run a nowcast

```bash
python scripts/run_nowcast.py
```

### 4. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

Click **🔄 Run Nowcast** in the sidebar to fetch live data and generate results.

### 5. Build point-in-time features (for a downstream model)

```bash
python scripts/build_features.py --verify   # check the generator is leak-free first

# Then generate. This is the command behind every downstream number below:
# bare `build_features.py` starts in 2000 and would not reproduce them.
# Slow (one model fit per month), so months are fitted in parallel;
# --workers sets how many at once. Resumes from its incremental cache.
python scripts/build_features.py --start 1967-01-31 --step 1
```

The model is always fitted on data from `DataPipeline.DEFAULT_START_DATE`, the
same sample the live nowcast and the dashboard use, or from 20 years before
`--start` if that is earlier; `--pipeline-start` overrides that.

See [Point-in-Time Features](#point-in-time-features-for-downstream-models) for why this
is not the same as slicing the history out of a single `Nowcaster.run()`.

---

## Model Methodology

### Kalman Filter / State-Space Model

The core estimation engine is a linear Gaussian state-space model:

$$F_t = A \cdot F_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q)$$

$$Y_t = C \cdot F_t + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, R)$$

- $F_t \in \mathbb{R}^K$: latent factors ($K = 4$)
- $Y_t \in \mathbb{R}^N$: observed economic indicators ($N \approx 70$)
- Missing observations (ragged edge) are handled by skipping the Kalman update step
- Per-series publication lags (from `fred_series.yaml`) mask stale data at each date

### Dynamic Factor Model (EM Algorithm)

Parameters $(A, C, Q, R)$ are estimated via the EM algorithm:
- **E-step**: Kalman smoother computes sufficient statistics $\mathbb{E}[F_t | Y], \mathbb{E}[F_t F_t' | Y]$
- **M-step**: Closed-form OLS updates for all parameters
- **Initialization**: PCA on filled data for fast convergence
- **Post-processing**: Varimax rotation for interpretable factors, sign-alignment against anchor series
- **Filtered output**: Downstream models default to `filtered_factors_` (real-time safe) rather than `smoothed_factors_` to prevent look-ahead bias

### Mixed-Frequency Support (Mariano–Murasawa)

Quarterly series (GDP, credit conditions) are handled via state augmentation:

$$\tilde{F}_t = [f_t,\ f_{t-1},\ f_{t-2}]' \in \mathbb{R}^{3K}$$

The augmented observation equation for quarterly series becomes:

$$y_t^{(q)} = C^{(q)} (f_t + f_{t-1} + f_{t-2}) + \varepsilon_t$$

This allows monthly and quarterly data to be estimated jointly in a single Kalman pass without temporal aggregation.

### Hamilton (1989) Markov-Switching Model

Economic regimes follow a first-order Markov chain:

$$S_t | S_{t-1} \sim \text{Categorical}(P[S_{t-1}, :])$$

$$F_t | S_t = j \sim \mathcal{N}(\mu_j, \Sigma_j)$$

- **Filtered** probabilities via the Hamilton (1989) forward recursion — the default, and the only estimate safe to use as a historical series
- **Smoothed** probabilities via the Kim (1994) backward smoother, available as `smoothed_probs_` for retrospective turning-point dating (these condition on *t+1..T* and must not feed a supervised model)
- Fitted on the **cyclical** factor block (`real_activity`) rather than all of them.
  Hamilton's regime variable is the business-cycle state; including the inflation and
  financial-stress factors lets the mixture split on an inflation regime instead. When the
  choice was made, every factor together gave AUC 0.705 with 49% average recession occupancy
  (it fired half the time) and the cyclical block **AUC 0.820** at 33% — but that was
  measured on an earlier panel since found to be built on truncated data, and the comparison
  has not been re-run. On the rebuilt panel the cyclical configuration scores **0.873**.
  Configurable via
  `Nowcaster(rsm_factors=...)`; pass `None` to use every factor.
- Regime labels are assigned by ascending mean, so index 0 is always the recession state.
  `get_recession_probability()` resolves that column **positionally**, and a `regime_labels`
  ordering that contradicts the sort is rejected at construction rather than silently
  inverting the signal.
- Supports multi-regime (K > 2) with labels: recession / slowdown / recovery / expansion

### Sahm Rule

The Sahm rule indicator is:

$$\text{Sahm}_t = \overline{U}_{t}^{(3)} - \min_{s \in [t-12,\,t-1]} U_s$$

where $\overline{U}_{t}^{(3)}$ is the 3-month moving average of the unemployment rate. A value ≥ 0.50 has historically signalled every US recession since 1970.

The ensemble uses a logistic-smoothed version centred at the 0.50 threshold.

The threshold is in **percentage points of the unemployment level**, so this signal reads `DataPipeline.raw_levels_` rather than the modelling panel, whose columns are differenced and expanding-standardised. The same applies to the CFNAI −0.7 convention.

### Estrella–Mishkin Yield-Curve Probit

The canonical NY Fed recession indicator (Estrella & Mishkin, 1998):

$$P(\text{Recession}_{t+12}) = \Phi(\alpha + \beta \cdot \text{Spread}_t)$$

where $\text{Spread}_t$ = T10Y3M. Available as a standalone baseline via `RecessionProbit.estrella_mishkin()`.

### GDP Nowcast

OLS regression of actual quarterly GDPC1 growth against DFM factors:

$$\text{GDP}_q = \alpha + \boldsymbol{\beta}' \mathbf{f}_q + \varepsilon_q$$

The quarter being nowcast is held out of the fit, and the 90% interval uses the *predictive* standard error (residual variance inflated by leverage) rather than the in-sample residual standard error.

### Point-in-Time Features for Downstream Models

`Nowcaster.run()` fits every component on the sample it is given, so the
*history* it exposes is not what the model would have produced in real
time — the EM parameters, varimax rotation, factor normalisation and
probit coefficients all depend on the full sample. Slicing that history
into a feature table backtests on values nobody could have observed.

`src/models/walk_forward.py` builds the history the other way round: one
fit per as-of date, keeping only the final row. That row is safe because
at *t = T* the Kalman smoother coincides with the filter and the Kim
smoother coincides with the Hamilton filter.

```python
from src.models.walk_forward import generate_feature_panel, assert_point_in_time

features = generate_feature_panel(
    pipeline, start="2000-01-31", end="2024-12-31",
    step_months=1, cache_path="data/features.csv",   # slow; resumes from cache
)

# The gate to pass before a downstream model consumes the table:
assert_point_in_time(pipeline, early_cutoff="2016-12-31", late_cutoff="2019-12-31")
```

Each row carries more than a single probability, so a downstream model
can learn its own weighting rather than inheriting the fixed blend in
`Nowcaster.DEFAULT_WEIGHTS`:

| Feature group | Columns |
|---------------|---------|
| Latent factors | `factor_<name>`, plus 1/3/6-month changes |
| Ensemble components | `signal_rsm`, `signal_probit`, `signal_cfnai`, `signal_sahm` |
| Ensemble probability | `p_recession`, plus 1/3/6-month changes |
| Model uncertainty | `signal_dispersion` (spread across the four signals) |
| Regime dynamics | `p_stay_recession`, `expected_recession_duration`, `p_enter_recession`, `regime_age_months` |
| GDP | `gdp_nowcast`, `gdp_ci_width` |
| Timing | `knowable_at` |

**Join on `knowable_at`, not on the index.** The index is the reference
month; `knowable_at` is the date the row could first have been computed,
once its slowest input had printed. A January reading is not usable on
31 January.

Because the target is autocorrelated and the windows overlap, evaluate
with purged and embargoed cross-validation rather than standard k-fold.
And benchmark against the trivial alternative — the T10Y3M level, a
high-yield spread, and the Sahm rule as three raw features — before
concluding the factor machinery is earning its keep.

### How Performance Is Reported

Two conventions here are deliberate, and both make the headline numbers *lower*
than they would otherwise be:

**The decision threshold is fixed at 0.5.** Sweeping thresholds and reporting
metrics at the F1-maximising one selects a hyper-parameter on the evaluation
labels, which inflates accuracy, precision, recall and F1 together. Every
`RegimeBacktestResult` therefore also carries **ROC AUC** and the **Brier
score**, neither of which can be tuned on labels — those are the numbers to
compare across model versions.

**Signal orientation is fixed upstream, never inferred from labels.** The
recession column is column 0 by the ascending-mean sort, the DFM's factor signs
come from a loading-sum convention, and a contradictory `regime_labels`
ordering raises. Flipping a signal because it correlates negatively with the
test labels is a label leak, not a bug fix.

`RegimeBacktestResult.in_sample` marks results from the full-sample path, and
`summary()` prints a warning banner for them. `run()` dispatches to
`run_expanding()` by default, which refits at each step and reads only the final
row.

---

### Look-Ahead Safeguards

| Safeguard | Implementation |
|-----------|---------------|
| Expanding-window standardization | z-scores at time $t$ use only data through $t$ |
| Filtered factors | DFM defaults to `filtered_factors_`; RSM defaults to `filtered_probs_` |
| Ragged-edge masking | Per-series `publication_lag_days` masks observations not yet released at the run's `end_date` |
| Original releases | `build_features.py --vintages` serves each series *as it stood* on each date (ALFRED, and the Chicago Fed for CFNAI before 2011), and stops if CFNAI or unemployment was not yet available |
| NBER announcement lag | `nber_labels_available_at()` restricts labels to turning points the NBER had actually announced — they are published 5–21 months after the month they date |
| No forward fill or back fill | Stale data stays NaN; signals fall back to 0.5 rather than consuming a stale value |
| Fixed decision threshold | Metrics are reported at 0.5 alongside threshold-free AUC and Brier; tuning a cut-off on the evaluation labels inflates every number derived from it |
| Point-in-time features | `walk_forward.generate_feature_panel()` refits per as-of date and keeps only the final row |
| Prefix-invariance tests | `tests/test_no_leakage.py` (pipeline) and `tests/test_walk_forward.py` (model outputs) |

**What these do *not* cover.** A single `Nowcaster.run()` still fits every
component on the whole sample it is handed, so `get_ensemble_probabilities()`
returns an in-sample history. That is the right object for inspecting the
current state and for the dashboard, and the wrong one to use as a
model feature — use the walk-forward generator above for that.

---

## Project Structure

```
macro-regime-nowcaster/
├── config/
│   ├── settings.yaml              # Model hyperparameters, allocation weights
│   └── fred_series.yaml           # 75 FRED series with transforms, lags & frequencies
├── src/
│   ├── data/
│   │   ├── fred_client.py         # FREDClient with ALFRED vintage support (as_of)
│   │   ├── data_pipeline.py       # DataPipeline — transform, standardize, ragged-edge,
│   │   │                          #   raw_levels_ for threshold signals
│   │   ├── mixed_frequency.py     # Mariano–Murasawa cumulator & frequency alignment
│   │   └── ...                    # transforms, storage
│   ├── models/
│   │   ├── kalman_filter.py       # Kalman filter & smoother
│   │   ├── dynamic_factor_model.py # PCA + EM + varimax DFM (mixed-freq cumulator)
│   │   ├── regime_switching.py    # Hamilton Markov-switching (filtered + smoothed)
│   │   ├── recession_probit.py    # Supervised probit + Estrella-Mishkin classmethod
│   │   ├── sahm_rule.py           # Sahm recession indicator & logistic-smoothed signal
│   │   ├── regime_backtest.py     # NBER backtesting + announcement-lagged labels
│   │   ├── walk_forward.py        # Point-in-time feature generation for downstream ML
│   │   └── nowcaster.py           # End-to-end 4-signal ensemble orchestrator
│   ├── evaluation/                # Purged + embargoed CV splitter
│   ├── allocation/                # RegimeAllocator, Backtester
│   ├── agent/                     # NarrativeAgent (GPT), FedScraper, prompts
│   ├── dashboard/                 # Streamlit app (8 panels)
│   └── utils/                     # Logging, date utilities
├── tests/                         # pytest suite (fast subset: `-m 'not slow'`)
├── notebooks/                     # 5 Jupyter notebooks (EDA → full pipeline)
├── .github/workflows/tests.yml    # CI: fast suite on push, slow suite on PR
├── scripts/                       # CLI: fetch, train, nowcast, backtest, validate,
│                                  #   build_features, benchmark_features
├── docs/images/                   # README visualizations
├── pyproject.toml
├── requirements.txt
└── Makefile
```

---

## Data Sources

| Category | Example Series | Count |
|----------|---------------|-------|
| Labor Market | PAYEMS, UNRATE, ICSA, JTSJOL, JTSQUR, TEMPHELPS | 13 |
| Production & Activity | INDPRO, CFNAI, CFNAIDIFF, WEI, Empire/Philly/Dallas Fed | 15 |
| Financial Conditions | T10Y2Y, T10Y3M, BAMLH0A0HYM2, NFCI, ANFCI | 13 |
| Consumer & Housing | UMCSENT, PERMIT, HOUST, MORTGAGE30US, CSUSHPISA | 8 |
| Prices & Inflation | CPIAUCSL, PCEPI, T5YIE, MICH, DCOILWTICO | 9 |
| Money & Credit | M2SL, TOTBKCR, BUSLOANS, DRTSCILM, WRESBAL | 11 |
| International | DTWEXBGS, DCOILBRENTEU, VIXCLS | 3 |
| GDP | GDPC1, GDPDEF, A261RX1Q020SBEA | 3 |
| **Total** | | **75** |

Every id in `config/fred_series.yaml` is checked against the FRED API by
`tests/test_series_config.py` (opt-in, needs a key). Three shipped ids did not
exist — the Empire State and Philadelphia Fed codes had their `DI`/`DF`
infixes transposed, and the London bullion gold series had been delisted — and
because `DataPipeline` logs a warning and continues when a fetch fails, the
survey block was silently absent from the panel.

All data sourced from the [FRED database](https://fred.stlouisfed.org/) (Federal Reserve Bank of St. Louis). Quarterly series (GDP, credit conditions) are handled via Mariano–Murasawa state augmentation. ALFRED point-in-time vintages are supported for real-time backtesting.

---

## Configuration

Key settings in `config/settings.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.n_factors` | 4 | Number of latent factors |
| `model.n_regimes` | 2 | Recession / Expansion (supports 3 or 4) |
| `model.regime_labels` | `[recession, expansion]` | **Order matters.** Regimes sort by ascending mean, so the recession state must be listed first; the reverse order is rejected at construction |
| `model.ensemble.weights.probit` | 0.40 | Probit weight (supervised, class-balanced) |
| `model.ensemble.weights.rsm` | 0.20 | Markov-switching weight |
| `model.ensemble.weights.cfnai` | 0.20 | CFNAI signal weight |
| `model.ensemble.weights.sahm` | 0.20 | Sahm rule weight |
| `model.ensemble.probit.add_lags` | 3 | Lagged copies of each probit feature |
| `model.ensemble.probit.regularization` | 1.0 | L2 penalty; `fit_regularization_cv()` selects it by forward-chaining CV |
| `model.ensemble.probit.extra_features` | `Nowcaster.DEFAULT_PROBIT_CONFIG` | Series added to the DFM factors |
| `data.start_date` | 1947-01-31 | Start of the sample the model is fitted on; matches `DataPipeline.DEFAULT_START_DATE`, which the published results use |
| `data.vintage_dir` | data/vintages | ALFRED vintage storage |
| `agent.llm_model` | gpt-4o-mini | LLM for narrative generation |

The probit block under `model.ensemble` used to be read by nothing — `Nowcaster`
carried its own hard-coded copy with different values. It is now the single
source, passed through as `Nowcaster(probit_config=...)`.

---

## Running Tests

```bash
pytest tests/ -m "not slow"      # fast subset — use this while developing
pytest tests/ --cov=src          # everything, including the model refits
# or
make test
```

Tests that repeatedly refit the DFM/RSM are marked `slow`; they take
minutes rather than seconds because each one estimates the model many
times over.

Beyond the shape and smoke coverage, the suite pins the properties that
actually went wrong at some point:

| Test module | Property |
|-------------|----------|
| `test_no_leakage.py` | Pipeline output at *t* is unchanged by appending data after *t* |
| `test_walk_forward.py` | The same invariance for **model** outputs, plus a check that the guard fails on an injected leak |
| `test_signal_units.py` | Sahm/CFNAI receive published units, anchored to real 2008–09 history; a z-score is rejected |
| `test_regime_orientation.py` | P(recession) tracks the low-mean state under any labelling; reversed labels raise; output is not saturated |
| `test_dfm_recovery.py` | The DFM recovers a simulated factor space (canonical correlations), beats plain PCA, and survives 15% missing data |

---

---

## Measured Real-Time Performance

Every figure below comes from a **walk-forward**: 717 monthly refits from 1967
to September 2026, each fitted only on data available at that date and
contributing only its own final row. No number here is in-sample.

The sample covers **eight** recessions — 1969-70, 1973-75, 1980, 1981-82,
1990-91, 2001, 2007-09 and 2020 — and 85 recession months out of 717. Reaching
back past 1980 is what the reconstructed `TERM_SPREAD` and `CREDIT_SPREAD`
series are for: FRED's ready-made `T10Y3M` and `BAA10Y` start only in 1982 and
1986, which would cap the evidence at four recessions.

| Signal | AUC | Brier |
|--------|-----|-------|
| **Ensemble** | **0.936** | **0.0625** |
| Probit | 0.911 | 0.0714 |
| CFNAI signal alone | 0.891 | 0.0754 |
| Markov-switching (RSM) | 0.873 | 0.0974 |
| Sahm rule | 0.819 | 0.1601 |
| *Constant forecast at the 11.9% base rate* | 0.500 | 0.1045 |

**These figures were rebuilt in October 2026 on corrected data, and several
published claims did not survive.** Until then the FRED cache had been filled
by a caller starting in 1980, and because it never expired, every later run
that asked for history from 1947 silently got 1980 onward for 42 of its 80
series — CFNAI, unemployment, payrolls and industrial production among them.
For all of 1967–1979 the published panel's CFNAI and Sahm signals were
therefore **exactly 0.5 every month**: the fallback for "no data", scored as a
reading through the 1969-70 and 1973-75 recessions. See the
[audit](#correctness-audit). The ensemble's own AUC is unchanged at 0.936; what
moved is everything it was compared against, which had been handicapped.

### Does it beat CFNAI?

This is the question the project has to answer: its output should be worth more
than the free index it partly consumes. Block-bootstrapped over the eight
episodes, with weights fixed in advance:

| Metric | Ensemble − CFNAI | 95% CI | Verdict |
|--------|------------------|--------|---------|
| AUC | +0.045 | [−0.024, +0.126] | ahead, **not significant** (P = 0.88) |
| Brier | −0.0129 | [−0.0389, +0.0044] | ahead, **not significant** (P = 0.92) |

**Over the full sample, not demonstrably.** The ensemble is ahead on both
measures — 17% better calibrated — but neither interval excludes zero. This
README previously said both did (+0.070 AUC, 27% better calibrated). That was
measured against a CFNAI frozen at 0.5 for thirteen years while the ensemble's
probit kept working; given its real history, CFNAI rises from 0.866 to 0.891
and its Brier from 0.0999 to 0.0754.

**Split by era, the answer is clear — and it is the less flattering one for
today's use:**

| | months | Ensemble − CFNAI, AUC | Brier |
|---|---|---|---|
| before 1990 (4 recessions) | 279 | **+0.063 [+0.018, +0.126]** | **−0.038 [−0.122, −0.002]** |
| 1990 onward (4 recessions) | 438 | −0.017 [−0.078, +0.009] | +0.003 [−0.006, +0.034] |

Before 1990 the ensemble beats CFNAI decisively on both. Since 1990 CFNAI alone
is level or fractionally ahead (AUC 0.948 against 0.931). Four recessions a side
cannot say whether that is a structural change or the luck of the modern
episodes, but nothing here shows the ensemble adding to CFNAI in the era a
reader would actually be using it in.

The ensemble *is* the best-calibrated signal over the full sample (Brier 0.0625,
lowest in the table). And the Markov-switching model, given full history, now
scores 0.873 — up from 0.541. **Its zero weight in the ensemble was set from
measurements on the truncated data**, as was the rest of the weighting; the
weights have not been re-chosen, because doing so is a selection exercise that
would need its own out-of-sample design.

By horizon, it is a detector, not a forecaster:

| Horizon | Ensemble | CFNAI | Probit |
|---------|----------|-------|--------|
| 0m | **0.936** | 0.891 | 0.911 |
| 3m | **0.853** | 0.799 | 0.825 |
| 6m | **0.743** | 0.675 | 0.725 |
| 9m | 0.614 | 0.549 | **0.626** |
| 12m | 0.526 | 0.466 | **0.590** |
| 18m | 0.430 | 0.370 | **0.568** |

The ensemble leads out to six months. From nine months the probit — which reads
the yield curve and credit spreads — is the best of the three, and the ensemble
and CFNAI fall to chance and then *below* it: a high reading now predicts a
recovery a year or more out, not a recession. The dashboard plots these with
block-bootstrap bands; beyond 0m the gaps are not individually significant.

### Does it beat the professionals?

CFNAI is a free index; a sterner benchmark is what professional forecasters
said at the time. The Philadelphia Fed's
[Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/recess)
has asked every quarter since 1968Q4 for the probability that real GDP falls in
the survey quarter (`RECESS1`) and the next (`RECESS2`, the Anxious Index). It
is a consensus probability recorded in real time — what prediction markets
offer, with the 55 years of history they lack, covering all eight recessions.

**Point-in-time alignment is the whole game.** Each row is scored with the
latest survey *published* by that row's reference month-end — the model's own
information cutoff, since the walk-forward masks every input against it — using
the Philadelphia Fed's release dates. The 1990Q2 survey, for instance, was taken
retroactively in August 1990; treating it as known in May would hand it the
start of the July 1990 recession. Surveys before 1990Q2 have no published
release date, so results are shown under three assumed lags from the start of
the survey quarter — 45 days (modern practice; post-1990 surveys publish a
median 45 days in), 90 and 120 — plus the post-1990 sample where every date is
known.

The questions were fixed before any result was seen, and nothing else was
searched over: SPF alone against the ensemble, and a fixed, untuned 50/50
average of the two against the ensemble.

| | SPF − ensemble, AUC | 50/50 blend − ensemble, AUC | blend − ensemble, Brier |
|---|---|---|---|
| lag 45d (optimistic) | −0.020 [−0.054, +0.007] | +0.001 [−0.014, +0.014] | +0.002 [−0.004, +0.008] |
| lag 90d (central) | **−0.036 [−0.069, −0.012]** | −0.007 [−0.020, +0.002] | +0.004 [−0.002, +0.009] |
| lag 120d (conservative) | **−0.050 [−0.094, −0.016]** | −0.010 [−0.025, +0.001] | +0.004 [−0.001, +0.010] |
| post-1990 only | **−0.035 [−0.118, −0.003]** | −0.007 [−0.063, +0.010] | +0.003 [−0.007, +0.007] |

**The model beats the professionals** at the current horizon — significantly
in three of the four scenarios, and increasingly so as the SPF is denied
hindsight about its unknown early release dates.

**Blending them adds nothing**: every blend interval spans zero and every point
estimate after the optimistic lag leans the wrong way. The SPF was therefore
**not added to the model**.

| Horizon | Ensemble | SPF RECESS1 | SPF RECESS2 | Blend |
|---|---|---|---|---|
| 0m | **0.938** | 0.902 | 0.910 | 0.931 |
| 3m | **0.857** | 0.817 | 0.853 | 0.845 |
| 6m | **0.749** | 0.694 | 0.746 | 0.726 |
| 9m | 0.621 | 0.567 | **0.643** | 0.605 |
| 12m | 0.533 | 0.459 | **0.559** | 0.502 |
| 18m | 0.434 | 0.352 | **0.458** | 0.384 |

The model leads out to six months. From nine months the Anxious Index edges
ahead — though at twelve and eighteen months every signal here is at or below
chance, so the ordering there carries little meaning.

**This section first reported the opposite, and the difference is instructive.**
The first version aligned the SPF to each row's `knowable_at` — the reference
month plus 60 days — on the belief that this was the model's cutoff. It is not:
it is a conservative buffer for joining *downstream* targets. Because surveys
publish about 45 days into each quarter, those extra 60 days routinely handed
the SPF the *next* survey, and the result was a 50/50 blend that appeared to
add +0.025 AUC with an interval excluding zero. The error surfaced when the SPF
was about to be built into the model, on the strength of that result.
`tests/test_spf.py` now fails if a benchmark row can see a survey published
after its reference month.

```bash
pip install -e ".[benchmarks]"   # openpyxl, for the SPF .xlsx files
python scripts/measure_spf.py     # downloads the SPF files on first run
```

### Does it survive the data as first published?

Every figure above uses today's revised data, lagged to its release date: right
about *when* a number was known, not about *what* it said. This test rebuilds
each month from March 2001 on the figures as first published. March 2001 is when
the Chicago Fed's record of CFNAI releases begins; FRED's archive of it starts
only in 2011.

*Revised* is the control: the same series and observation dates, with today's
values, so the two differ only by revisions (bar 1984–2002 reserve balances,
which FRED has since withdrawn). *Published* is the panel behind the rest of this
README, on the same 309 months, 28 of them in recession.

| Signal | Original AUC | Brier | Revised AUC | Brier | Published AUC | Brier |
|---|---|---|---|---|---|---|
| Ensemble (p_recession) | 0.936 | 0.0591 | 0.931 | 0.0554 | 0.928 | 0.0593 |
| CFNAI alone | 0.938 | 0.0694 | 0.942 | 0.0574 | 0.943 | 0.0567 |
| Probit alone | 0.838 | 0.0721 | 0.892 | 0.0655 | 0.900 | 0.0752 |
| Markov-switching alone | 0.922 | 0.1079 | 0.917 | 0.0957 | 0.902 | 0.0811 |
| Sahm alone | 0.820 | 0.1445 | 0.853 | 0.1397 | 0.853 | 0.1397 |

**No sign that revisions flatter the ensemble's ranking.** Original minus revised
AUC is +0.005 [−0.111, +0.054]; Brier is +0.004 [−0.018, +0.019], slightly worse.
Those intervals are wide: with three recessions, a loss of 0.1 AUC cannot be
excluded.

**Against CFNAI, still no significant edge.** On original data the two tie on AUC
(−0.002 [−0.103, +0.008]) and the ensemble is ahead on Brier
(−0.010 [−0.027, +0.043]), not significantly. CFNAI's first releases cross 0.5 in
15 expansion months against 8 on revised data; the ensemble goes from 8 to 9.
That is a reason to test the blend further, not evidence that it wins.

At the fixed 0.5 threshold the ensemble catches 14 of the 28 recession months on
either version of the data.

```bash
pip install -e ".[benchmarks]"      # openpyxl, for the Chicago Fed file
python scripts/fetch_vintages.py    # about ten minutes, once
python scripts/build_features.py --vintages --start 2001-03-31 --output data/features.original.csv
python scripts/build_features.py --vintages --vintage-values revised --start 2001-03-31 --output data/features.revised.csv
python scripts/measure_revisions.py
```

### Caveats that bound every number above

**Eight episodes is still a small sample.** Doubling it from four reversed
several conclusions during development, and correcting the pre-1980 data
reversed another. Treat differences of a few AUC points as noise unless an
interval says otherwise.

**It detects rather than forecasts.** At twelve months the ensemble is at 0.526,
indistinguishable from chance; the probit, at 0.590, is the better long-horizon
reader.

**COVID was caught late in real time.** The ensemble read 7% at the end of
February 2020 and 8% at the end of March, then 97% at the end of April, the
recession's last month (68% on the data as first published). It then stayed above
50% through July, three months after the recession ended. Monthly data published
with a lag cannot resolve a two-month recession any faster, and the DFM, the
Markov-switching model and the probit all assume recessions emerge from a
slowly-evolving latent state, which February 2020 gave no sign of.

**FRED revises history.** The cache now refreshes daily, so each rebuild uses
FRED's latest revised data for every month, not what was first published. The
published figures will drift slightly from rebuild to rebuild. The data behind
the pre-October-2026 figures is kept locally under `data/snapshots/2026-03-03/`
(see its `README.txt`); `build_features.py --cache-dir <snapshot> --no-refresh`
rebuilds from it.

Reproduce with:

```bash
python scripts/build_features.py --step 1 --start 1967-01-31   # the panel
python scripts/measure_recession.py                            # every figure above
```

**The first takes roughly 40 minutes** with six workers on a 14-core laptop, and
hours with one — 717 separate model fits, which is the point: a
cheaper history would not be point-in-time. A fresh run refreshes the FRED cache
once and then pins it, so every window sees the same data; an interrupted run
resumes on that same pinned data. `data/` is gitignored, so a fresh clone pays
this cost once before `scripts/benchmark_features.py` will run. Use `--step 3`
while iterating.

## Is It Useful Downstream?

The reason to build this rather than read CFNAI off the Chicago Fed website is
that its output should be worth more than the free index it partly consumes.
`scripts/benchmark_features.py` tests that on forward NASDAQ targets under
purged and embargoed walk-forward CV.

Three rules make it honest: features join on **`knowable_at`**, not the
reference month; folds are **purged and embargoed** — on a target built from
overlapping forward windows, shuffled k-fold reports ~+0.69 correlation where
the truth is zero (`tests/test_purged_cv.py` asserts exactly this); and the
ridge is **standardised, with its penalty selected by a purged inner loop**
inside each training fold — an L2 penalty on raw columns is decided by the units
each feature happens to be recorded in rather than by the data, and a
leave-one-out inner search on an overlapping forward target under-regularises,
because the held-out point shares price history with neighbours that stay in the
training set.

5 folds, 713 monthly observations (1967–2026), 3-month horizon, ridge. IC is the
mean fold correlation; R² is measured against the *training* mean — the naive
forecast actually available at prediction time.

| Feature set | return IC | return R² | vol IC | vol R² | drawdown IC | drawdown R² |
|---|---|---|---|---|---|---|
| CFNAI only | +0.04 | −0.00 | +0.24 | −0.00 | +0.11 | +0.00 |
| p_recession only | +0.06 | −0.00 | +0.05 | −0.01 | +0.02 | −0.00 |
| regime signals (4) | +0.03 | −0.01 | +0.26 | −0.02 | +0.15 | −0.00 |
| factors only | −0.01 | −0.01 | +0.10 | −0.14 | +0.08 | −0.07 |
| full regime panel | −0.04 | −0.01 | +0.09 | −0.32 | +0.02 | −0.33 |

**Direction and drawdown: no.** R² never exceeds +0.001 in any cell, at 3, 6
and 12 months. Nothing here beats predicting the historical average for returns
or for the worst peak-to-trough move.

**Read every IC here against noise.** On this sample — five purged folds of
about 700 autocorrelated monthly observations — circularly shifting the target
out of alignment and refitting routinely produces ICs of +0.15 to +0.20, and
single draws past +0.25. `scripts/scrutinise_signal.py` measures that null for
any candidate, alongside per-fold and per-era results and a second estimator.
Validated on synthetic data, it detects a planted effect of IC ~0.4 every time
and is borderline at ~0.2.

### Volatility: one hypothesis, not a finding

Four volatility candidates were put through that test. Three fail:

| candidate | 3m IC | share of null ≥ observed (3m / 6m / 12m)¹ | why it fails |
|---|---|---|---|
| regime signals, GBM | +0.06 | 0.29 / 0.14 / 0.78 | inside the null at every horizon |
| factors, ridge | +0.08 | 0.22 / 0.16 / 0.18 | inside the null; carried by 1996–2006, mostly negative before |
| **CFNAI alone, ridge** | **+0.235** | **0.01 / 0.03** / 0.55 | survives everything except selection — below |
| regime signals, ridge | +0.264 | 0.00 / 0.03 / 0.46 | the same signal: CFNAI is one of the four |

¹ 100 null draws, except CFNAI's 3- and 6-month figures, which are from 2,000. At
100 draws CFNAI also showed 0.00 at both horizons; that was the limit of the
resolution, not a clean result.

**CFNAI alone ranks short-horizon volatility** better than anything else here:
positive in all five folds at 3 and 6 months, positive in both halves of the
sample, the economically sensible sign (weak activity, higher volatility), and
outside 99% of 2,000 null draws at three months. It does *not* forecast the
level — R² is zero — and it fails at twelve months.

**It is not claimed as a finding, by a standard fixed before the decisive run.**
It was noticed as the best of roughly 90 cells (5 feature sets × 2 models × 3
targets × 3 horizons). Surviving that much selection needs p well below 0.05/90 ≈
0.0006; the bar set in advance was to beat all 2,000 null draws. It beats 99%
at three months and 97% at six, and the largest null draws (+0.263, +0.278)
exceed it. p ≈ 0.01 on the best of ninety is roughly what chance produces.

It is worth testing on data it was not selected from — another equity index,
or the months still to come — and nowhere else. Note what it is, too: the free
index this project was built to improve on. Adding the other three regime
signals moves it from +0.235 to +0.264.

**Two earlier volatility results were retracted**, and the record is kept rather
than overwritten. An IC of +0.40 on 1990–2026 disappeared when the sample was
extended to 1967. An IC of +0.16 from the latent factors, positive in every fold
and the basis for a dashboard panel since removed, came from a factor model
whose EM diverged on long windows. And until October 2026 this section reported
CFNAI's 3-month volatility IC as **−0.21** — the sign reversed once CFNAI stopped
being a constant 0.5 before 1980. Every one of them looked convincing at the
time.

```bash
python scripts/benchmark_features.py --horizon 3
python scripts/scrutinise_signal.py --features signal_cfnai --model ridge --n-null 2000
```

**Wide feature sets still lose.** The full 35-column panel has the worst R² on
volatility (−0.32) and drawdown (−0.33): with standardisation every column
competes on equal terms, and a wide fit against a handful of recessions is
mostly variance.

### What this means if you were planning to use it

- **Directional prediction: no.** Nothing in this repository supports it.
- **Drawdown: no.** R² is no better than +0.001 anywhere.
- **Volatility: a hypothesis.** CFNAI's level as a *ranking* signal for 3–6
  month volatility is the one candidate that survives per-fold, per-era and null
  checks, and fails only the correction for having been selected from ninety.
  Test it out of sample before relying on it, and expect the ranking, not the
  level.
- **Regime state as a conditioner or interaction term** remains the most
  defensible use, and the ensemble's calibration — the lowest Brier score of any
  signal here — is the reason to prefer `p_recession` over a raw indicator for it.

---

## Correctness Audit

An audit of this codebase found several defects that silently corrupted the
model's output while the whole test suite passed. They are fixed, and each now
has a regression test that fails without the fix. Recording them here because
the numbers this project produced before the fixes are not comparable with the
ones it produces now.

| Defect | Effect | Now |
|--------|--------|-----|
| Sahm rule read the panel's **z-scored first difference** of `UNRATE` instead of the unemployment level | The 0.50pp threshold was compared against a unitless z-score. The signal fired in 87% of months against 27% for the real rule, and correlated **−0.067** with it, while carrying 20% of the ensemble weight | Threshold signals read `DataPipeline.raw_levels_`, captured before the transform step. `Nowcaster._raw_level()` raises if given values outside published-unit ranges |
| CFNAI's −0.7 convention applied to an expanding z-score | Threshold drifted with the sample standard deviation | Same fix |
| `regime_labels: [expansion, recession]` in `settings.yaml` | Regimes sort by *ascending mean*, so the name "recession" landed on the expansion state. On a synthetic chain with known states, correlation with truth was **−1.000** instead of +1.000. Affected `run_nowcast.py` and `run_validation.py` | Column resolved positionally; contradictory orderings raise |
| Backtest evaluation used the test labels three ways: probit trained on its own evaluation window, threshold tuned for F1, RSM sign chosen by correlation | `corr(probit, NBER) = +0.906` was a leakage artefact | All three removed (a fourth instance was found in `_evaluate`). Fixed threshold plus AUC/Brier |
| RSM stored **Kim-smoothed** probabilities, which condition on *t+1..T* | Historical values shifted by up to 0.12 as future data arrived, contradicting the README's own look-ahead claims | Filtered and smoothed both retained; filtered is the default |
| Probabilities clipped to `[0.05, 0.95]` / `[0.02, 0.98]` | Output latched onto the bounds — 421 of 434 months sat at a bound, leaving no usable gradation | Numerical guard only, plus CV-selected regularisation and `calibration_report()` |
| DFM factor sign was unidentified when no anchor series matched | The SVD sign is arbitrary, so the ascending-mean regime sort was effectively a coin flip. The old label-correlation auto-flip had been masking this | Loading-sum sign convention, with anchors overriding |
| Factor names assigned by column position after varimax | Varimax does not preserve ordering, so the factor labelled "inflation" could be the financial-stress factor — and was then sign-aligned against the wrong anchors | Names matched to factors by loading evidence (`scipy.optimize.linear_sum_assignment`) |
| ALFRED vintage support was never called, and requested a *range* of vintages | Every backtest ran on fully-revised data | Wired through `DataPipeline(use_vintages=True)`; both realtime bounds pinned to the as-of date |
| NBER labels used before the NBER announced them | Turning points are published 5–21 months after the month they date | `nber_labels_available_at()` filters by announcement date |
| Three FRED ids did not exist: the Empire State and Philadelphia Fed codes had their `DI`/`DF` infixes **transposed**, and the gold series was delisted | `DataPipeline` warns and continues on a failed fetch, so the survey block was silently absent from the panel | Corrected; `tests/test_series_config.py` validates every id (opt-in live check) |
| `.gitignore` contained bare `data/` and `models/` | These match a directory of that name at **any depth**, so `src/data/` and `src/models/` — the DFM, Kalman filter, regime model, probit, nowcaster and backtester — were never under version control | Anchored to `/data/` and `/models/` |
| Allocation backtest charged no transaction costs | Turnover was computed and reported but never deducted, flattering a strategy that rotates most of the book at a regime switch | `Backtester(transaction_cost_bps=10.0)`, charged on the L1 weight change |
| **The GDP nowcast was never calibrated.** FRED stamps `GDPC1` at the *start* of its quarter while resampling the monthly factors gives quarter *ends*, so the two indexes never intersected | `_calibrate_gdp` raised "Only 0 common quarters", the exception was caught, and every nowcast used a hard-coded 2.5% trend with a fabricated band — while the README advertised an OLS-calibrated figure | GDP is rolled onto quarter-ends before aligning. The fitted interval is much wider than the fabricated one, which is the honest width |
| **The EM diverged on panels spanning 2020**, producing NaN loadings; the failure surfaced only later inside varimax's SVD as "SVD did not converge" | 40 of 710 walk-forward windows died, every one in 2020 or later — so the failures clustered on exactly the dates a live dashboard asks about | The EM stops on divergence and keeps the last good estimate; varimax refuses non-finite input; the Kalman filter's `pinv` retries with ridge regularisation |
| **The divergence guard above tested `np.isfinite` only** — and overflow reaches ~1e300 while staying perfectly finite, so `last_good` kept absorbing already-diverged iterates. The "last finite estimate" it fell back to had an `R` so large the Kalman gain underflowed to zero, leaving every state at its zero initialisation | 808 months of factors all exactly `0.0`, with finite parameters, the right shape and no error. 30 of 716 walk-forward windows. The guard written to turn a crash into a graceful fallback turned it into a silent fabrication instead | `_params_are_sane` requires parameters to be finite **and** O(1)-scaled; on a standardised panel every parameter is order unity. `fit()` also raises if all factors have zero variance, so a degenerate fit fails in the estimator rather than four layers downstream |
| **Both guards above treated the symptom. The EM itself was not a correct EM, and nothing pinned the factor scale.** Traced per iteration on the 832-month panel: `Q` rose 1.1 → 62 → 4.2e4 → 1.1e6 while the idiosyncratic variances collapsed toward zero, and `max|A|` reached 51 with its eigenvalues pinned at 0.99 — drift along a non-orthogonal similarity transform, which a state-space model is only identified up to. The `Q` M-step was also missing its `A·P_{t-1}·A'` term, so it was not the maximiser and EM's monotonicity guarantee did not hold | The guard stopped the EM at iteration ~32 and kept an under-converged fit in which **two of five factors carried no loadings** (max loading 0.2% of the panel's largest, 0.0% of variance). Everything downstream was computed from it — including AUC 0.951 and the volatility result below — and the match-quality ratio could not see the empty factors, scoring one of them 1.13 "evidenced" | `C` is orthonormalised each iteration (`C = USV'`, `M = SV'`), which removes the unidentified directions exactly — observation and lag-1 covariance are preserved, verified. `Q` uses the true M-step. Idiosyncratic variance is floored at 1%, because `TERM_SPREAD` and `CREDIT_SPREAD` sit in the panel beside all four of their components and can otherwise be fitted exactly. The EM now converges on every window: 0 divergences in 716, against 30+ before. A scale-aware `_factor_strength` sits beside the ratio, and the RSM refuses an empty factor |
| **The volatility result was an artefact of the diverging EM, and the dashboard shipped a panel on it.** The factors appeared to rank forward NASDAQ volatility with out-of-sample IC +0.16, positive in all 15 fold-horizon combinations | A dashboard panel was built on that result, with a caption hard-coding the evidence. Rebuilt with the EM fixed, the same specification measures +0.009 / −0.010 / +0.031 at 3 / 6 / 12 months; the wider benchmark set keeps a weak, era-dependent +0.08. The caption stayed confidently wrong, and the gauge kept rendering a colour-coded percentile of noise | Retracted here and in [Is It Useful Downstream?](#is-it-useful-downstream). The panel was first gated on its own measured evidence, then **removed**: the best remaining candidate (regime signals under a GBM) sat at the edge of a circular-shift null distribution, below what this sample can resolve, and a section that permanently reports "no usable signal" implies there might be one. `scripts/scrutinise_signal.py` — per-fold, per-era, cross-estimator and null-distribution checks, itself validated on planted signals — is what any future candidate has to pass first |
| **There was no inflation factor, and two rates factors had no name.** At K=4 the price series loaded at 0.01-0.17 on every factor. The match-quality metric compared anchors to a factor's *average* loading, which flatters a low-magnitude factor — "inflation" scored 1.81 on a factor whose top loadings were BAA, the regional-Fed surveys and `CREDIT_SPREAD` | With no names for the yield-curve and long-rates factors, whichever label was left over absorbed them — which is how `labor_market` became a yield-curve factor in the first place | Quality is measured against the 90th-percentile loading, not the average; `yield_curve` and `long_rates` are named and anchored; the default is K=5. **The fifth factor is now `credit_premium`, not `inflation`.** With the EM fixed, the panel supports five factors (contributions 49 / 19 / 14 / 11 / 8%, no empty ones), but the one labelled inflation never was: it correlated +0.37 with CPI year-on-year against +0.61 for `long_rates`, its top loadings were `AAA10Y`, `BAA10Y`, `DFF` and `T10Y2Y`, and the CPI anchors reached only 0.12 on it. It is anchored on the corporate-over-Treasury spreads it actually measures and scores 1.59. Inflation is not missing from the model — it is in `long_rates`, where nominal yields should carry it. All five factors now clear the evidence threshold, and `yield_curve` rose 1.72 → 2.20 once the rate *levels* `DFF` and `TB3MS` were dropped from its slope anchors |
| **A factor's *name* was trusted where the loadings did not support it.** `labor_market` was assigned to a factor whose strongest loadings were BAA, AAA and GS10 — bond yields — and the regime model was fitted on it by name. Anchor sets also overlapped (`PAYEMS` served two names), making the assignment ill-posed and the tie-break arbitrary | The recession probability tracked the level of interest rates: the RSM read 99.9% while every other signal was calm | Anchor sets are disjoint; the DFM reports a match-quality score per name and warns when one is not evidenced; the RSM selects factors by that score rather than by label. RSM went 0.999 → 0.003 and saturation 90% → 2% |
| **Three of four signals reported the 0.5 fallback as if it were a reading.** Publication lags mask the last month or two of every series — by design — but the ensemble read `.iloc[-1]`, saw NaN and fell back to 0.5. Separately, `max_column_missing` of 0.9 kept the *quarterly* `DRTSCILM` in a monthly panel, where it is 67% missing, and requiring it non-NaN then dropped two rows in three and emptied the probit's training set | The dashboard showed "Probit 50.0%", indistinguishable from a genuine coin-flip reading, and the headline probability averaged fill values with real ones | Signals use the latest *published* observation and report its date; the headline is computed from those point estimates so it cannot disagree with the breakdown beside it; the column threshold is 0.5 and the quarterly feature is gone |
| **The probit never trained in 64% of months.** `fit()` dropped every row containing a NaN, so one feature with no data in the training window emptied the whole training set; the exception was caught and the signal left at its 0.5 default | Measured as AUC 0.718 and "below chance beyond nine months", prompting a confident structural story about 1970s oil shocks. It was not underperforming — it was not running. Alive, it scores **0.901** | Columns are screened before rows: a feature absent from the window is excluded from the fit and from prediction. Partial missingness is imputed with training-fold means |
| **An extended walk-forward silently lost six of ten recessions.** `_quarterly_to_monthly` called `.index.min()` on an empty series, giving `NaT`; series starting after the as-of date correctly return nothing and took down the entire window | A run launched to cover 1967-2025 produced only 1996-2025, and reported "DONE" with a row count that looked plausible | Empty input is treated as the normal condition it is. The runner keeps WARNING-level logging so failed windows are visible |
| `ragged_edge_mask` did ~38k scalar `.loc` writes per call | Dominated pipeline time in expanding backtests | Vectorised: **37× faster**, bit-identical output |
| **The FRED cache never expired, and held whatever date range its first caller asked for.** `get_series` passed its start and end dates straight to FRED and cached the result under the series id alone; the cache was filled on 2026-03-03 by a caller starting in 1980 and never refreshed | Two failures from one cause. Every later run asking for history from 1947 silently got 1980 onward for **42 of 80 series** — so for all of 1967–1979 the published panel's CFNAI and Sahm signals were **exactly 0.5 every month**, the no-data fallback, scored as readings through two recessions. That handicapped CFNAI made the ensemble's edge over it look significant (+0.070 AUC, 27% better Brier); with real history it is +0.045 and 17%, neither significant, and since 1990 nil. And every cached run — CLI nowcast, walk-forward, benchmarks, backtests — used macro data ending January 2026 for seven months (the dashboard, which builds an uncached client, was unaffected) | The client always fetches and caches a series' full history and slices locally. Latest-value caches expire after a day; vintage caches never do; a failed refresh serves the stale copy with a warning naming its age. `build_features.py` refreshes once and pins the cache for the run, so a resumed rebuild cannot mix snapshots. `fetch_data.py --no-cache`, which had been parsed and never read, now works. The truncated data and the panel built from it are kept under `data/snapshots/2026-03-03/` |
| **A pandas-4 deprecation was hidden from the test suite twice over.** `Pandas4Warning` subclasses `DeprecationWarning`, which pytest ignored wholesale; and the synthetic tests gave every series identical dates, so the deprecated union-sort never even fired | Found only by running on real data after a fresh install pulled pandas 3.0. The panel was not at risk — an explicit `sort_index` follows the `concat` — but the next pandas-4 change would have surfaced in production, not in CI | Deprecations triggered from `src` are now test errors (third-party internals stay ignored), `sort=True` is explicit, and a test aligns series that start on different dates |
| **`requirements.txt` contradicted `pyproject.toml`**: it kept `streamlit>=1.28` after the dashboard moved to `width="stretch"`, which needs 1.50 | Docs and CI install from `pyproject.toml`, but deploy targets such as Streamlit Community Cloud read `requirements.txt` — and would install a dashboard that crashes at its first chart | Synced; `tests/test_dependency_lists.py` fails if the two disagree on a shared package or `requirements.txt` misses a runtime dependency |
| **A failed DFM fit was written into the feature panel as a row of zeros.** 25 of 690 rows had every factor exactly `0.0`, `signal_rsm` exactly 0.5 and `p_stay_recession` exactly 0.0 | The RSM was fitted on a degenerate input, fell back to an uninformative 0.5, and the row was emitted complete. They clustered in 2020 and later — 11 of them in the final 25 months, where a downstream model weights them most | An all-zero final factor row raises, so `generate_feature_panel` logs and skips the window instead of inventing one |
| **`expected_recession_duration` was unbounded.** `1/(1-p)` was guarded only against `p == 1.0` exactly, which float64 almost never produces — an estimated `p` of 0.9999999999946 clears that test | Eight rows exceeded 1e6; the largest was **7.5e11 months**, and it drove the benchmark's design matrix to `rcond` 1e-23 | Saturated at the sample length, which is also the honest bound: with T observations, `p = 1 - 1/T` and `p = 1 - 1/(100T)` imply the same data |
| **`generate_features_asof` defaulted to `n_factors=4`** after the validated default became 5, and `build_features.py` had no flag to override it | The documented way to rebuild the panel produced a configuration nobody had measured — and with five names competing for four factors, the assignment dropped `long_rates` entirely | The default derives from `Nowcaster.DEFAULT_FACTOR_NAMES` |
| **`build_features.py` pinned the data pipeline to `start_date="1980-01-01"`** with no override, while the panel behind every downstream number starts in 1967 | The first 120 windows failed with "empty panel" — one warning each — and the run carried on. The panel would have been written 13 years and **two recessions** short (1969-70 and 1973-75, most of what the reconstructed spreads were added to recover) with a cheerful row count | The pipeline start derives from `--start` with 20 years of run-up; `--pipeline-start` overrides. `generate_feature_panel` now counts skipped windows and raises past `max_failure_fraction` (5%) |
| **The test suite's results depended on collection order.** `conftest.py` created one module-level `RNG = default_rng(42)` and every session-scoped fixture drew from it; session fixtures are built lazily, in the order tests first request them | `synthetic_panel` was one panel under `pytest tests/` and a different one under `pytest tests/test_dynamic_factor_model.py`. A green suite was partly a statement about collection order — which is how a test asserting **the reverse of what varimax does** survived (it claimed rotation makes factors *less* correlated; measured, rotation moves them 0.037 → 0.785 while improving loading simple structure 0.629 → 0.784) | Each fixture seeds its own generator. `tests/test_suite_determinism.py` fails on a generator at conftest module scope, or a randomising fixture that does not seed itself |
| **The downstream benchmark measured units, not features.** `Ridge(alpha=1.0)` on raw columns: the L2 penalty is not scale-invariant, and a coefficient scales as `1/sd`, so the penalty bites hardest on the *narrowest* columns — probabilities at sd ~0.1 sat beside `expected_recession_duration` at sd ~3e10 | How hard each feature was shrunk was decided by the units it was recorded in. Standardising alone moved the full-panel return R² from −0.299 to −3.355. The verdict did not change — every R² stays negative — but the published numbers were an artifact of scale | `StandardScaler` + `RidgeCV` inside the pipeline, refitted per training fold so neither sees the test fold, with alpha selected from a grid. The GBM is untouched: trees split on order |
| **The dashboard capped the latent-factor grid at four plots** (`min(len(factor_cols), 4)` sizing a single row) | The fifth factor vanished when the validated default moved to K=5 — no error, no gap in the layout, and four plots in a row look complete | The grid wraps; every factor is plotted whatever K is, and each title carries its match-quality score |


**A note on how these were found.** All of the failures above were silent: an
exception swallowed by a `try/except`, a fallback of 0.5 that looks like a
legitimate probability, a "DONE" line with a plausible row count, and a NaN
comparing false against a threshold. Each produced *numbers*, and those numbers
supported confident, wrong conclusions until something was reconciled against a
count that did not match. The tests added alongside each fix assert the
behaviour rather than the absence of an exception, because an exception was
never raised.

The 0.5 fallback is the worst offender, and it is worth stating as a design
rule: **a sentinel that is indistinguishable from a legitimate output will be
mistaken for one.** Every signal now carries the reference date of the
observation behind it, so a stale or unavailable reading is visible rather than
inferred.

Two patterns recurred often enough to be worth naming.

**A guard is code, and fails the same way the code does.** The EM divergence
guard was written to stop a crash from propagating NaN. It tested `np.isfinite`,
overflow reaches 1e300 while staying finite, and so it converted a loud failure
into 808 months of silent zeros — the exact failure mode it existed to prevent,
one level up. A fallback path needs the same scrutiny as the path it protects,
and a test that actually exercises it: every guard here is verified by reverting
the fix and confirming its test fails.

**A literal that restates something the model owns will go stale in silence.**
Six instances, each rendering a plausible number while disagreeing with the
model: the dashboard's ensemble weights, its "N active" signal count, its
factor-count slider, its factor-plot cap, the walk-forward's `n_factors`, and
this README describing the ensemble as an equal-ish four-way blend long after it
had become a two-signal one. Nothing reads prose or a UI string, so nothing
failed. The rule is to name the attribute rather than transcribe its value —
`tests/test_ensemble_weights.py` and `tests/test_dashboard_defaults.py` now fail
when something restates one, and writing this paragraph tripped that test, which
is the intended behaviour.

The one change here that is a **modelling opinion rather than a bug fix** is the
RSM factor restriction described under [Hamilton (1989) Markov-Switching
Model](#hamilton-1989-markov-switching-model): fitting on the cyclical block
instead of every factor lifted AUC from 0.705 to 0.820 when measured — on a panel since
found to be built on truncated data, and not re-run since. Set
`Nowcaster(rsm_factors=None)` to restore the previous behaviour.

---

## Academic References

1. Hamilton, J.D. (1989). *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*. Econometrica, 57(2), 357–384.
2. Kim, C.J. (1994). *Dynamic Linear Models with Markov-Switching*. Journal of Econometrics, 60(1-2), 1–22.
3. Doz, C., Giannone, D., & Reichlin, L. (2012). *A Quasi Maximum Likelihood Approach for Large Approximate Dynamic Factor Models*. Review of Economics and Statistics, 94(4), 1014–1024.
4. Stock, J.H., & Watson, M.W. (2002). *Forecasting Using Principal Components from a Large Number of Predictors*. JASA, 97(460), 1167–1179.
5. Bańbura, M., & Rünstler, G. (2011). *A Look into the Factor Model Black Box*. IJF, 27(2), 333–346.
6. Mariano, R.S., & Murasawa, Y. (2003). *A New Coincident Index of Business Cycles Based on Monthly and Quarterly Series*. Journal of Applied Econometrics, 18(4), 427–443.
7. Estrella, A., & Mishkin, F.S. (1998). *Predicting U.S. Recessions: Financial Variables as Leading Indicators*. Review of Economics and Statistics, 80(1), 45–61.
8. Sahm, C.R. (2019). *Direct Stimulus Payments to Individuals*. In *Recession Ready: Fiscal Policies to Stabilize the American Economy*, Hamilton Project, Brookings Institution.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
