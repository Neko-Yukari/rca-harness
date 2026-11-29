#!/usr/bin/env bash
set -euo pipefail
# E01 Stage 1 Smoke Test (10 cases on OpenRCA Market/cloudbed-1)
/usr/bin/python3 -m evirca.run --root ${OPENRCA_ROOT:-/data/openrca} --system Market/cloudbed-1 --tag smoke10_qwen3-14b-awq --out_dir ${WORK_DIR:-./work/evirca_e01} --workers 4 --resume --config results/E01_stage1_smoke10/config.yaml --limit 10
python3 ${OPENRCA_REPO:-../OpenRCA}/main/evaluate.py -p results/E01_stage1_smoke10/raw_predictions/smoke10_predictions.csv -q results/E01_stage1_smoke10/raw_predictions/smoke10_query.csv -r results/E01_stage1_smoke10/raw_predictions/official_eval_report.csv
