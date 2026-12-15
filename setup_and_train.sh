#!/usr/bin/env bash
# Usage: ./setup_and_train.sh denglish [hf_data_directory]
#        ./setup_and_train.sh hotel-agent /path/to/reviewed-hotel.jsonl
set -euo pipefail
cd "$(dirname "$0")"
project="${1:-}"
if [[ "$project" != "denglish" && "$project" != "hotel-agent" ]]; then
  echo "Usage: $0 denglish [HF_DATA_DIRECTORY] | hotel-agent APPROVED_JSONL" >&2
  exit 2
fi
if [[ "$project" == "denglish" ]]; then
  hf_data="${2:-hf_data}"
  if [[ -f "$hf_data/pretrain_de_vi.txt" && -f "$hf_data/german_tutor.jsonl" && -f "$hf_data/source_manifest.json" ]]; then
    if ! python - "$hf_data/source_manifest.json" <<'PY'
import json
import sys
manifest = json.load(open(sys.argv[1], encoding='utf-8'))
if not any(source.get('repo') == 'koalareads/kr-vocab-synth-20260327-v3'
           for source in manifest.get('sources', [])):
    raise SystemExit('German tutor export is outdated; refreshing it')
PY
    then
      python fetch_hf_german.py --output "$hf_data" --reuse-export
    fi
  else
    python fetch_hf_german.py --output "$hf_data"
  fi
  python data_preparation.py --viesi-german --input-jsonl "$hf_data/german_tutor.jsonl"
  python - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path('processed_dataset/denglish-viesi-de/dataset_manifest.json').read_text())
if manifest['train_examples'] < 100 or manifest['eval_examples'] < 10:
    raise SystemExit('Need at least 100 selected German train and 10 eval examples before renting GPU')
PY
  python train_viesi.py --stage pretrain --corpus "$hf_data/pretrain_de_vi.txt"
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
