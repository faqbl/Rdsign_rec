#!/usr/bin/env bash
set -euo pipefail

# Run 3-round evolution loop inside trainer container or local python environment.
# Examples:
#   bash scripts/run_rounds.sh dry-run
#   bash scripts/run_rounds.sh real cpu

MODE="${1:-dry-run}"
DEVICE="${2:-cpu}"
ROUNDS="${3:-3}"
RUN_TAG="${4:-exp_scheme_b}"

PYTHONPATH=. python3 -m src.pipeline.loop \
  --mode "$MODE" \
  --device "$DEVICE" \
  --rounds "$ROUNDS" \
  --run-tag "$RUN_TAG" \
  --strategies active random
