#!/usr/bin/env bash
# Reproduce everything from scratch.  Needs Python packages in requirements.txt and Java 17+.
set -euo pipefail
cd "$(dirname "$0")"
DATA="${GP_DATA:-data}"
mkdir -p "$DATA/seed" "$DATA/main" "$DATA/stress"
[ -f "$DATA/seed/POSOCO_data.csv" ] || curl -L -o "$DATA/seed/POSOCO_data.csv" https://robbieandrew.github.io/india/data/POSOCO_data.csv
python src/data_preparation/generate_dataset.py "$DATA/main"   "$DATA/seed/POSOCO_data.csv"
python src/data_preparation/generate_dataset.py "$DATA/stress" "$DATA/seed/POSOCO_data.csv" --profile stress
for P in main stress; do
  python src/data_preparation/build_sequences.py --raw "$DATA/$P/readings_raw.parquet" --meters "$DATA/$P/meters.csv" --out "$DATA/$P/sequences.npz"
done
python src/models/train_baseline.py
python src/models/train_deep.py cnn bilstm hybrid transformer --seeds 3
for s in compare_models stress_test early_detection error_analysis calibration attention_analysis ablation benchmark; do
  python "src/evaluation/$s.py"
done
python src/inference/make_demo_sample.py
