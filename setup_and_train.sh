#!/usr/bin/env bash
# Usage: ./setup_and_train.sh denglish
#        ./setup_and_train.sh hotel-agent /path/to/reviewed-hotel.jsonl
set -euo pipefail
cd "$(dirname "$0")"
project="${1:-}"
if [[ "$project" != "denglish" && "$project" != "hotel-agent" ]]; then
  echo "Usage: $0 denglish | hotel-agent APPROVED_JSONL" >&2
  exit 2
fi
if [[ "$project" == "denglish" ]]; then
  python data_preparation.py
else
  if [[ -z "${2:-}" ]]; then
    echo "hotel-agent requires an approved, anonymized JSONL export" >&2
    exit 2
  fi
  python data_preparation1.py --approved-jsonl "$2"
fi
python train.py --project "$project"
python upload_hf.py --project "$project" # dry run; publish only after review
