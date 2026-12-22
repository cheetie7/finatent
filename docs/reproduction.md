# Reproduction and data handoff

Use the repository root as the working directory. Config paths are relative to it. Keep full market data, financial reports and weights outside version control; this repository intentionally ships code, small reference snapshots and result summaries only. The fixed public-reference mappings in `docs/reference` are evidence for comparison, not a substitute for the original runtime files.

## Research-stage names

| Stage | Identifiers |
|---|---|
| Industry-screening pilot | `models/screening/`, 20-session relative-return research (see [legacy notes](legacy_screening.md)) |
| Absolute-return commodity models | `models/commodity/model.py` and `config/commodity_models*.yaml`: M1 Factor MLP; M2 Stock LSTM; M3 stock+factor; M4 stock+factor+commodity; M5 stock+factor+fundamental; M6 full model |
| Exposure ranking | M1/M2/M3 = 19/24/29-factor LightGBM, M4 commodity state only, M5 commodity state+exposure; M6=M4+M1, M7=M4+M3, M8=M4+MLP, M9=M4+LSTM+MLP |
| Commodity sequence ranking | M10/M11/M12 = shared commodity-state LSTM plus M1/M8/M9 stock score, respectively |

A ranking-stage M6 is a tree hierarchy, while an absolute-return M6 is a four-branch neural return regressor. Always use stage-aware module and configuration names.

## Local artifacts

The following are the actual runtime paths, not GitHub download links. Request the original artifacts (including manifests and immutable weights) from the research owner when reproducing the frozen results.

| Required local asset | Purpose |
|---|---|
| `data/normalized/pilot_2019_2025/trading_calendar.parquet` | Unified market calendar |
| `data/commodity/stock_pool.parquet`, `stock_pool.csv`, `commodity_stock_mapping_initial.parquet` | Reviewed universe and fixed association evidence |
| `data/commodity/prices/`, `stock_inputs/`, `raw/` | Commodity native quotes, market stock inputs, official PDF and contract sources |
| `data/commodity/issue_resolution/continuous_returns.parquet` | Roll-corrected futures returns |
| `data/commodity/stage2_initial/features.parquet`, `labels.parquet`, `manifest.json` | Daily stock/commodity features and calendar labels before Factor/Fundamental V2 |
| `data/commodity/factor_v2/`, `fundamental_v2/fundamental_v2_pit_fields.parquet` | Quantitative factors and verified PIT financial events |
| `data/commodity/fundamental_v2/dataset/`, `dataset_multi_horizon/` | Earlier regression datasets, anchors, masks and scaler records |
| `data/commodity/exposure_factor_v1/` | Raw stock/pair panels, native states, manifest |
| `data/commodity/exposure_commodity_sequence_v1/` | Deduplicated 20×5 sequence arrays, stock/group indexes and saved scaler |
| `experiments/commodity_v2/<experiment>/` | Original weights, prediction CSVs, configs, and evaluation/robustness intermediates |

Raw report collection, vendor and exchange data endpoints can change. Financial V2 extraction includes stage-specific scripts under `data/commodity/fundamental_v2/{other,pit}` and PDFKit Swift helpers. Those scripts have local file and intermediate prerequisites; use the archived PIT field table for ranking reproduction, or coordinate source recovery and original extraction audit evidence. The macOS verification binary in `pit/extract.py` is expected at `/private/tmp/fundamental-v2-pit-check`; build it from `pit/check.swift` if replaying that path. No personal home-directory paths are needed. A clean checkout alone does not include the original historical input files or previously pruned experimental checkpoints.

## Available data-building commands

Run with the correct input artifacts and in an isolated copy of the artifact workspace. Some historical scripts write their conventional output directories. Collection commands are network/data-provider dependent. The commodity [collection notes](../data/commodity/README.md), [historical data notes](../data/historical/README.md) and [data guide](../data/README.md) document prerequisites.

```bash
python -m data.commodity --help
python -m data.commodity prices
```

Use the actual standalone stock-input and dataset modules:

```bash
python -m data.commodity.collect_stock_inputs --kind daily
python -m data.commodity.collect_stock_inputs --kind factors
python -m data.commodity.collect_stock_inputs --kind finance
python -m data.commodity.build_initial_mapping
python -m data.commodity.stage2 --config config/commodity.yaml
python -m data.commodity.factor_v2
python -m data.commodity.build_fundamental_v2_dataset
python -m data.commodity.audit_fundamental_v2_dataset
python -m data.commodity.build_multi_horizon_dataset
python -m data.commodity.exposure_factors
```

Contract data and continuous-return reconstruction are handled by `collect_contracts.py`, `reconstruct_contract_returns.py`, and `resolve_rollover_issues.py`. The PIT scripts and original report collectors are retained, including all namespace-local Python and Swift dependencies. They are not safe to import as a smoke test because some entry scripts have top-level data writes.

## Reproducing ranking experiments

Use a fresh artifact directory tree at the expected relative locations. These modules depend on earlier saved results and may reject an existing output. The trained ranking chronology is:

```bash
python -m data.commodity.exposure_single_factor_analysis
python -m data.commodity.exposure_lightgbm_experiment
python -m data.commodity.exposure_lightgbm_rounds
python -m data.commodity.exposure_lightgbm_test_2025
python -m data.commodity.exposure_lightgbm_failure_diagnostics
python -m data.commodity.exposure_commodity_only_ablation
python -m data.commodity.exposure_hierarchical_ranking
python -m data.commodity.exposure_hierarchical_robustness
python -m models.commodity.exposure_neural_experiment --device auto
python -m models.commodity.exposure_neural_report
python -m models.commodity.exposure_neural_frozen_2025 --device mps
python -m data.commodity.exposure_commodity_sequence
python -m models.commodity.exposure_commodity_lstm_experiment --device auto
python -m models.commodity.exposure_commodity_lstm_report
python -m models.commodity.exposure_commodity_lstm_frozen_2025 --device mps
python -m models.commodity.exposure_commodity_lstm_frozen_report
```

For frozen inference alone, obtain the earlier experiment directories and matching weights instead of retraining. MPS may be replaced by CPU or CUDA for supported inference, but floating-point predictions can vary across devices. Existing hard-coded experiment selections (epoch 1/11/17) are the frozen historical configurations, and replay validates exact data and model hashes. Running the full chronology is exploratory research using 2025 previously; it does not create a new independent holdout.

## Earlier absolute-return experiments

The `models/commodity/runner.py`, `round1.py`, `horizon_ablation.py`, `capacity_experiment.py`, `fusion_dropout_experiment.py`, `standalone_experiment.py` and frozen evaluation/diagnostics retain the original architectures, metrics, and reusable training logic. Example on local prepared data, writing to a new run directory:

```bash
python -m models.commodity.runner --config config/commodity_models_round1.yaml --commodity copper --model stock_factor --output-dir experiments/reproduction_example
```

Historical per-commodity frozen choices and archived aggregate outcomes are in [absolute-return results](results/absolute_return). Some intermediate experimental checkpoints/scripts were previously cleaned up; reproducing those historical trajectories requires retraining or an original archive, not resetting the repository.

## Verification

```bash
python -m unittest discover -s tests -v
```

Real-data and frozen-artifact tests need the local files above. CUDA tests skip on non-CUDA machines, MPS tests require access to Apple Metal. Tests include small smoke optimizer steps, not formal experiments. For a clean checkout with no data, the synthetic ranking and tie tests can run with:

```bash
python -m unittest discover -s tests -p 'test_exposure_hierarchical*.py' -v
```
