#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON_BIN:-$project_root/.venv/bin/python}"
experiment_config="${1:-config/experiment_formal.yaml}"
run_root="$(mktemp -d "$project_root/experiments-formal-XXXXXX")"
directories=()
for model in factor_mlp stock_lstm lstm_factors industry_aware; do
  "$python_bin" -u -m models.screening.training.runner \
    --config "$experiment_config" --model "$model" --output-dir "$run_root/$model" \
    | tee "$run_root/$model.log"
  directory="$(tail -n 1 "$run_root/$model.log")"
  directories+=("$directory")
done
"$python_bin" -m models.screening.training.summary "${directories[@]}" \
  --output "$run_root/validation_comparison.csv"
printf 'Results saved in %s\n' "$run_root"
