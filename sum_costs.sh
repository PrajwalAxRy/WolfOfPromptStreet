#!/usr/bin/env bash
# Sum estimated_cost_usd across all run_stats.json files under reports/.
set -eu

# Resolve the reports directory relative to this script's location.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORTS_DIR="${1:-$SCRIPT_DIR/reports}"

if [ ! -d "$REPORTS_DIR" ]; then
  echo "Reports directory not found: $REPORTS_DIR" >&2
  exit 1
fi

# Find every run_stats.json, pull out estimated_cost_usd, print each, then sum.
find "$REPORTS_DIR" -type f -name run_stats.json -print0 \
  | xargs -0 grep -H '"estimated_cost_usd"' \
  | sed -E 's/[[:space:]]*"estimated_cost_usd"[[:space:]]*:[[:space:]]*([0-9.]+).*/\1/' \
  | awk -F: '
      {
        cost = $NF
        file = $1
        for (i = 2; i < NF; i++) file = file ":" $i
        printf "%-12s %s\n", cost, file
        total += cost
        count++
      }
      END {
        print "------------------------------------------------------------"
        printf "Runs counted : %d\n", count
        printf "Total cost   : $%.6f\n", total
      }'
