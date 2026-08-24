#!/usr/bin/env bash
set -euo pipefail
source .venv/Scripts/activate
python -m preference_lab.cli validate data/sample_preferences.jsonl
python -c "from preference_lab.cli import app; app(['evaluate', 'configs/local.yaml'])"
cat outputs/metrics.json
