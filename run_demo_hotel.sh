#!/usr/bin/env bash
# Train an isolated synthetic hotel-agent adapter on the current CUDA pod.
set -euo pipefail
cd "$(dirname "$0")"

python generate_demo_hotel_data.py
python data_preparation1.py \
  --approved-jsonl processed_dataset/hotel-demo.jsonl \
  --output processed_dataset/hotel-agent-demo
python train.py --project hotel-agent --demo

echo "DEMO/SANDBOX adapter: outputs/hotel-agent-demo"
