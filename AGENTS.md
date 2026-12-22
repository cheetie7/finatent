# Agent Instructions

## Project Overview

This repository has two main areas:

- A company research agent that uses LangGraph to produce Markdown reports covering company information, industry analysis, fundamentals, valuation, and investment recommendations.
- A stock ranking research pipeline that collects historical A-share data, builds features and labels, and trains and evaluates PyTorch models.

Read the root `README.md` and the relevant directory README before changing a component. Some directories contain scaffolding rather than implemented features.

## Code Map

- `workflows/company_research/`: research workflow, nodes, and state.
- `tools/`, `schemas/`, `app/cli/`: data tools, structured outputs, and report export.
- `data/historical/`, `data/pipeline/`: historical data collection, normalization, features, and labels.
- `models/screening/`: datasets, models, training, and evaluation.
- `config/`: data, model, and experiment configuration.
- `tests/`: regression tests.

## Coding Guidelines

- Keep changes focused and follow the existing module boundaries and code style.
- Prefer simple, readable code with clear names and straightforward control flow.
- Avoid unnecessary defensive programming. Add validation, fallbacks, and exception handling only for realistic failure cases at meaningful boundaries. Do not hide errors that should be fixed.
- Avoid speculative abstractions and duplicate checks. Use existing helpers when they make the code clearer.
- When changing an interface, feature order, data field, or evaluation rule, update the affected callers, configuration, tests, and documentation.
- Do not overwrite existing local changes or generated artifacts. Review the diff before finishing.

## Data and Research Integrity

- Historical features must use only information available at the relevant point in time. Align financial data with announcement and provider update dates to avoid look-ahead bias.
- Preserve the time-based training, validation, and test splits. Fit winsorization and scaling parameters on training data only.
- Preserve the meaning of missing values. Do not fill them merely to make a pipeline pass.
- Explain how changes to the stock universe, industry mapping, labels, sample filtering, or metrics affect comparability with earlier results.
- Do not invent market data, financial figures, industry classifications, or experiment results. Distinguish verified findings from assumptions.
- State data sources, key assumptions, and limitations in investment research outputs. Do not present model valuations or pilot results as guaranteed returns.

## Local Files and Credentials

- Never expose or commit secrets from `.env`. Update `.env.example` when adding configuration options.
- Treat `data/raw/`, `data/cache/`, `data/normalized/`, `data/processed/`, `reports/`, and experiment directories as local generated artifacts, not routine code changes.
- Full data collection, formal training, and external model calls can be costly. Run them when the task requires them, and record the configuration and input data used.

## Verification

Run commands from the repository root. Start with tests relevant to the change:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Some tests require locally generated Parquet data. If that data is unavailable, report which tests could not run; do not report them as passing. See `models/screening/training/README.md` for small training runs. Formal training is not a default check for routine code changes.

When finishing a task, summarize the changes, checks run, results, and any remaining data or environment limitations.
