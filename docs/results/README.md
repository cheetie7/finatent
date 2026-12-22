# Selected historical experiment evidence

The files in these directories are compact copies of existing result tables and configuration records, with the original numeric results preserved. They are for inspection and provenance; they are not consumed automatically by the training pipeline.

| Directory | Scope | Original local experiment directories (relative to `experiments/commodity_v2/`) |
|---|---|---|
| [absolute_return](absolute_return) | Original 60-session absolute-return prediction | `final_frozen_test_2025` |
| [neural_ranking](neural_ranking) | M6/M8/M9 and previous ranking baselines | `exposure_neural_rank_seed42`, `exposure_neural_frozen_2025` |
| [commodity_sequence](commodity_sequence) | M10–M12 and matched controls | `exposure_commodity_lstm_seed42`, `exposure_commodity_lstm_frozen_2025` |

Configuration records reference the original artifact paths and SHA-256 fingerprints. Those large datasets and trained weights are intentionally local and must be obtained separately from the research owner or regenerated through the corresponding pipeline. The snapshots are observational historical results; the 2025 period was reused in exploratory analyses.
