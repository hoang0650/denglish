#!/usr/bin/env bash
# Usage: ./setup_and_train.sh denglish /path/to/reviewed-corpus.txt /path/to/reviewed-german.jsonl
#        ./setup_and_train.sh hotel-agent /path/to/reviewed-hotel.jsonl
set -euo pipefail
cd "$(dirname "$0")"
project="${1:-}"
if [[ "$project" != "denglish" && "$project" != "hotel-agent" ]]; then
  echo "Usage: $0 denglish REVIEWED_CORPUS APPROVED_GERMAN_JSONL | hotel-agent APPROVED_JSONL" >&2
  exit 2
fi
if [[ "$project" == "denglish" ]]; then
  if [[ -z "${2:-}" || -z "${3:-}" ]]; then
    echo "Denglish VIESI needs a reviewed German/Vietnamese corpus and approved German tutor JSONL" >&2
    exit 2
  fi
  python data_preparation.py --viesi-german --approved-jsonl "$3"
  python - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path('processed_dataset/denglish-viesi-de/dataset_manifest.json').read_text())
if manifest['train_examples'] < 100 or manifest['eval_examples'] < 10:
    raise SystemExit('Need at least 100 reviewed German train and 10 eval examples before renting GPU')
PY
  python train_viesi.py --stage pretrain --corpus "$2"
  python train_viesi.py --stage sft --steps 300 --lr 5e-5
else
  if [[ -z "${2:-}" ]]; then
    echo "hotel-agent requires an approved, anonymized JSONL export" >&2
    exit 2
  fi
  python data_preparation1.py --approved-jsonl "$2"
  python train.py --project hotel-agent
  python upload_hf.py --project hotel-agent # dry run; publish only after review
fi
