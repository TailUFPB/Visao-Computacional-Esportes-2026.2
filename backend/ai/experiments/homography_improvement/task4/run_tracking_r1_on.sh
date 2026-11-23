#!/usr/bin/env bash
# Roda o tracking da rodada 1 (antes e depois, congelados) nos trechos passados como argumento.
# Uso: bash experiments/homography_improvement/task4/run_tracking_r1_on.sh <trecho> [...]
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
T=experiments/homography_improvement/task4
for stem in "$@"; do
  v=videos/paulista/trechos/$stem.mp4
  case "$stem" in
    Paulista_E2_*) cfg=experiments/homography_improvement/configs/paulista_e2.json ;;
    *) cfg=experiments/homography_improvement/configs/paulista_final.json ;;
  esac
  ref=$T/references/$stem.json
  log=outputs/task4/$stem/last_stage.log
  run() { $PY $R --config "$cfg" --video "$v" "$@" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }
  echo "== $(date +%H:%M:%S) $stem"
  rm -f "outputs/task4/$stem/metrics/identity.json"
  run --team-selection first features
  run track --name before
  run evaluate --names before --references "$ref"
  run --team-selection best --variant after features
  run --variant after --params $T/after_tracking.json track --name after
  run --variant after evaluate --names after --references "$ref"
done
echo DONE
