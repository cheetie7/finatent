# Finatent — Commodity-aware A-share stock ranking

## Project Overview

Finatent combines an A-share company research agent with a reproducible research framework for commodity-aware stock prediction. The agent in `workflows/company_research/` produces structured company research reports. The quantitative research in `data/commodity/` and `models/commodity/` is the main focus of this repository release.

The final research model is **M9 (ranking stage)**, a hierarchical stock ranker combining a frozen commodity-state LightGBM model and a stock LSTM + MLP. M6 is its tree-model benchmark; M12 is the commodity-sequence neural benchmark.

## Research Motivation

Commodity producers have overlapping exposures to underlying markets. Commodity returns may contain common industry information, while stock prices, valuation factors and financial statements differentiate firms. Directly feeding all signals to one network may not generalize across market regimes. The research therefore progressed from absolute stock-return regression and feature ablations to per-stock exposure factors, pooled cross-sectional ranking and hierarchical selection.

## Research Questions

- Does commodity information improve future stock-return prediction relative to stock-only information and simple historical-mean benchmarks?
- Do company-specific commodity exposures provide incremental cross-sectional information?
- Can separate commodity-group and stock-level ranking improve the head of the ranked stock universe?
- Does a sequence model of commodity states improve on a static commodity model, and do the improvements survive changes in evaluation dates and stock membership?

## Dataset Construction

| Item | Final ranking study |
|---|---|
| Original stock universe | 66 A-share stocks |
| Mapped universe | 49 stocks, 79 stock–commodity links |
| Commodities | Brent, SC crude, natural gas, coking coal, copper, gold, lead, zinc |
| Mutually exclusive mapping combinations | 11 |
| Horizon | 60 A-share market trading sessions |
| Train | 2021–2023, 31,720 stock/date rows |
| Validation | 2024, 8,871 rows, 182 prediction dates |
| Cross-year evaluation | 2025, 8,851 rows, 183 prediction dates |

The price inputs use historical stock bars and backward-adjusted close, domestic continuous futures returns with contract-roll handling, and native Brent/Henry Hub spot observations. The pipeline uses one A-share market calendar and keeps label endpoints inside the corresponding split. The 2020 period supplies historical warm-up. The original company/commodity mapping uses the fixed research assumption recorded in [reference snapshots](docs/reference/commodity_mapping_snapshot.csv); historical business evidence is not fully date-by-date verified.

Financials come from official report extraction and audited PIT field versions. Financial records become usable on the first market session after disclosure. Unverified fields remain missing. Market states use source and availability dates strictly earlier than the prediction date, following the original conservative daily availability rule.

## Feature Engineering

- Stock sequence: 60 sessions × 6 features (1-, 20- and 60-day adjusted returns, 20-day return volatility, log amount and turnover). The sequence mask handles unavailable observations.
- Original quantitative factors (12): four valuation ratios, momentum/reversal, liquidity and volatility. M1 and M8/M9 additionally use 20-day stock momentum.
- Six fundamental factors: reported ROE, gross margin, parent net margin, debt ratio, current ratio and cash ratio. M1/M8/M9 use the latest PIT report. Earlier absolute-return models use four consecutive reports with masks.
- Five commodity-state factors: momentum at 5, 20 and 60 native observations, 20-day volatility and deviation from the 20-day moving average.
- Five company exposure factors: 120-day beta, 60-day correlation, beta change, exposure momentum and stock deviation. Rolling beta/correlation require valid interval-aligned returns. Multi-commodity exposures are calculated per commodity then averaged equally.

The ranking dataset retains 28 raw factors, with `stock_mom_20` used as an additional control. M8/M9 take the same 19 static features as M1 (13 quantitative, 6 fundamental), concatenated with 19 validity masks. Static clipping at training 1%/99% and standardized values use training-only statistics. Stock and commodity sequence scalers also use training-only observations. LightGBM retains NaNs natively.

Absolute return is adjusted close at t+60 divided by adjusted close at t, minus one. The ranking target is computed each day among eligible mapped stocks: 2 × (average ascending rank − 1)/(N − 1) − 1. Ties receive average ranks.

## Model Architecture

| Ranking model ID | Commodity primary key | Individual stock secondary key |
|---|---|---|
| M6 | M4, 200-tree commodity-state LightGBM | M1, 200-tree LightGBM (19 factors) |
| M8 | M4 | MLP, 38 → 64 → 32 → 1 (epoch 1) |
| **M9** | **M4** | **LSTM(6,32) + static MLP(38,64,32), fusion 64 → 32 → 1 (epoch 11)** |
| M12 | Commodity LSTM(5,16), 20-state sequence, head 16 → 8 → 1 (epoch 17) | Same frozen M9 stock network |

M9 has 11,809 trainable stock-network parameters; M4 is frozen. M12's commodity encoder has 1,617 parameters and is shared with M10/M11. Dropout is 0.1 in the neural rankers.

Earlier absolute-return models are named by actual configuration keys (`factor_mlp`, `stock_lstm`, `stock_factor`, `stock_factor_commodity`, `stock_factor_fundamental`, `full_model`), and their historic M1–M6 numbering refers to a different experiment. See [model IDs and reproduction](docs/reproduction.md).

## Hierarchical Ranking Framework

```mermaid
flowchart TD
    C["Five commodity-state factors"] --> M4["Frozen commodity LightGBM M4"]
    S["60 × 6 stock sequence + mask"] --> L["Stock LSTM → 32"]
    F["19 factors + 19 masks"] --> P["Static MLP → 32"]
    L --> J["Fusion → stock score"]
    P --> J
    M4 --> R["Lexicographic ranking"]
    J --> R
    R --> T["Daily Top-K, fractional tie weights"]
```

The primary score is shared within each mutually exclusive commodity-mapping combination. Stocks are sorted descending by the primary score and then by secondary score when primary scores tie; exact double ties use average ranks. Top-K boundary ties share the remaining nominal slots equally. The neural stock ranker does not update M4. See `data/commodity/exposure_hierarchical_ranking.py`.

## Experimental Setup

Early regression models predict absolute 60-session returns using independent commodity pools, with MSE, MAE, RMSE, RankIC and out-of-sample R² against historical mean. Multi-horizon, capacity, dropout, data-window and commodity-lookback experiments explored generalization.

The final rankers share a deduplicated stock pool. LightGBM uses regression on normalized ranks (fixed 200 trees in the later comparison). M8/M9 use AdamW, learning rate 0.001, weight decay 0.0001, batch 128, gradient clipping 1.0, seed 42 and 100 epochs. Best checkpoint selection is validation hierarchical RankIC. M10–M12 use a shared commodity LSTM trained with stock-count weighted group/date MSE; the best epoch maximizes the mean of the three validation hierarchical RankICs. No 2025 outcome is used to choose these checkpoints.

Evaluation uses daily cross-sectional Spearman and non-annualized RankICIR, Top5/Top10 returns relative to the contemporaneous equal-weight stock pool, exact group/within-group RankIC decomposition, 60 offset non-overlapping evaluations and leave-one-stock-out sensitivity tests.

## Main Results

Earlier absolute-return frozen model results in 2025 were below the historical-mean benchmark for all eight commodities. The subsequent ranking experiments show a different tradeoff.

| Model | 2024 RankIC | 2024 Top5 excess | 2025 RankIC | 2025 Top5 excess | 2025 Top10 excess |
|---|---:|---:|---:|---:|---:|
| M6 | 0.0433 | 3.75% | 0.0343 | 4.67% | 1.66% |
| M8 | 0.0358 | 2.08% | 0.0435 | 4.44% | 1.60% |
| **M9** | 0.0369 | 3.14% | 0.0536 | **5.65%** | **2.26%** |
| M10 | 0.0585 | -2.63% | 0.0658 | -0.31% | -1.10% |
| M11 | 0.0510 | -3.23% | 0.0743 | -1.25% | -1.54% |
| M12 | 0.0523 | -2.32% | **0.0851** | 1.14% | -0.59% |

M9 has the strongest two-year equal-weight Top5/Top10 excess in this particular comparison. Commodity LSTM improves whole-pool RankIC but performs worse in selecting the highest-return groups and Top-K stocks. Removing two large contributors substantially reduces the observed excess. These are descriptive results; overlapping 60-session outcomes are not realized portfolio compounding.

See [selected results and frozen configuration records](docs/results/README.md). The supplied final report should be added at `docs/Finatent_Report.md`; see [research documentation](docs/README.md).

## Installation

Run from the repository root, using Python 3.13 (the research environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CPU, Apple MPS and CUDA are supported where available. LightGBM requires its native runtime (on macOS, install the OpenMP runtime if required). Requirements declare direct packages; a complete lockfile is not currently available. The financial extraction workflow also contains macOS PDFKit/Swift verification utilities. For the optional company research agent, copy `.env.example` to `.env`, supply your own API key and run `python main.py 600519.SH`.

## Data Preparation

Large source and derived datasets, financial PDFs, checkpoints and full experiment outputs stay local. A fresh clone is not self-contained for real-data tests or frozen inference. Coordinate a read-only artifact handoff with the research owner, preserving the relative paths and recorded hashes. [Data preparation and exact reproduction steps](docs/reproduction.md) lists the required artifacts and available commands for data builders. The [original commodity data notes](data/commodity/README.md) give further collection and audit details.

## Training and Evaluation

Run only after the prerequisites in the reproduction guide exist, in a fresh artifact workspace so original experiments are preserved.

```bash
python -m unittest discover -s tests -v
python -m models.commodity.exposure_neural_experiment --device auto
python -m models.commodity.exposure_neural_report
python -m models.commodity.exposure_neural_frozen_2025 --device cpu
python -m models.commodity.exposure_commodity_lstm_experiment --device auto
python -m models.commodity.exposure_commodity_lstm_report
python -m models.commodity.exposure_commodity_lstm_frozen_2025 --device cpu
python -m models.commodity.exposure_commodity_lstm_frozen_report
```

For exact device-level reproduction of the original neural predictions use `--device mps` on a compatible Mac. The frozen evaluation commands enforce saved input hashes and reject existing output directories. A fresh retraining may produce different hashes; the code records and checks the weights and artifacts belonging to the selected run. Commands and upstream LightGBM order are documented in the [reproduction guide](docs/reproduction.md).

## Project Structure

```text
config/                    Data, legacy regression and final ranker settings
data/historical/           Raw market providers and historical normalization
data/pipeline/             Original industry-screening feature pipeline
data/commodity/            Commodity data, mapping, PIT, Dataset and rating features
  fundamental_v2/          Report extraction and versioned PIT source scripts
  exposure_*.py            Final factor dataset and ranking/robustness components
models/screening/          Original industry-screening models
models/commodity/          Return regressors and final exposure rankers
tests/                     Synthetic and real-artifact regression tests
docs/                      Research navigation, compact results and references
workflows/company_research/ Company agent orchestration
tools/, schemas/, harness/ Agent tools, types and runtime helpers
experiments/               Local generated artifacts (ignored)
```

## Limitations

The stock universe is small, commodity mappings are fixed research assumptions, and disclosure/release evidence is incomplete for some historical observations. Overlapping labels and offset/stock-removal analyses are dependent. Validation-based selection and repeated 2025 exploration prevent a claim of independent confirmation. Positive Top-K excess is highly concentrated in a few stocks. No trading transaction costs or executable portfolio backtest are included.

## Future Work

Validate mappings and release timestamps with additional historical evidence, assess broader universes and genuinely unseen market periods, and study the relationship between group-ranking calibration, head selection and exposure concentration. Retain explicit artifact manifests and synchronized preprocessing for future experiments.
