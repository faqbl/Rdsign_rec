#!/usr/bin/env bash
set -euo pipefail

# Publish a completed Label Studio round as an immutable dataset version snapshot.
# Usage:
#   bash scripts/publish_dataset_version.sh v1 v0 path/to/ls_export.json online_reflow "Round 1 feedback"
#   bash scripts/publish_dataset_version.sh v0 "" data/manifests/pool_cold_start.jsonl public "Initial cold start"

VERSION="${1:?version required, e.g. v0/v1}"
PARENT="${2:-}"
INPUT="${3:?input JSONL or Label Studio export JSON required}"
SOURCE_CAT="${4:-public}"
NOTES="${5:-}"

ARGS=(--version "$VERSION" --source-category "$SOURCE_CAT" --notes "$NOTES")
if [[ -n "$PARENT" ]]; then
  ARGS+=(--parent-version "$PARENT")
fi

if [[ "$INPUT" == *.json ]]; then
  ARGS+=(--ls-export-json "$INPUT")
else
  ARGS+=(--input-manifest "$INPUT")
fi

PYTHONPATH=. python3 -m src.exporters.version_snapshot "${ARGS[@]}"
