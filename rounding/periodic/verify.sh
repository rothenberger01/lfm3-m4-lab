#!/usr/bin/env bash
# Run as: lake env bash verify.sh
set -euo pipefail
cd "$(dirname "$0")"
lean --version
if [[ "$(lean --short-version)" != "4.22.0" ]]; then
  echo "Expected Lean 4.22.0" >&2
  exit 1
fi
build=$(mktemp -d "${TMPDIR:-/tmp}/periodic-check.XXXXXXXX")
trap 'rm -f "$build"/*.olean; rmdir "$build"' EXIT
export LEAN_PATH="$build${LEAN_PATH:+:$LEAN_PATH}"
for mod in Periodic Defs Counting Trans Block Diagonal Low Row Tail Normalize Reach Collision Curvature Pair Energy Mixing Extinction Asymptotic RationalF Ratio Limits Survival GeneralLaw; do
  echo "Checking $mod.lean"
  lean -j2 -DwarningAsError=true -o "$build/$mod.olean" "$mod.lean"
done
echo "Checking standalone file with --trust=0"
lean -j2 --trust=0 -DwarningAsError=true single/PeriodicAll.lean
echo "All checks passed."
