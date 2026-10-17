#!/usr/bin/env bash
# Tracking antes (regras de cor do jogo + escolha do Thiago) e depois (team_selection best,
# parâmetros congelados em task4/after_tracking.json) em todos os trechos, e avaliação cega.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
T=experiments/homography_improvement/task4
for v in videos/paulista/trechos/*.mp4; do
  stem=$(basename "$v" .mp4)
  case "$stem" in
    Paulista_E2_*) cfg=experiments/homography_improvement/configs/paulista_e2.json ;;
    *) cfg=experiments/homography_improvement/configs/paulista_final.json ;;
  esac
  ref=$T/references/$stem.json
  run() { $PY $R --config "$cfg" --video "$v" "$@" > outputs/task4/last_stage.log 2>&1 || { tail -20 outputs/task4/last_stage.log; exit 1; }; }
  echo "== $(date +%H:%M:%S) $stem"
  rm -f "outputs/task4/$stem/metrics/identity.json"
  run --team-selection first features
  run track --name before
  run evaluate --names before --references "$ref"
  run --team-selection best --variant after features
  run --variant after --params $T/after_tracking.json track --name after
  run --variant after evaluate --names after --references "$ref"
  run --variant after render --name after
done
echo DONE
