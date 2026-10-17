#!/usr/bin/env bash
# Inferência (independe das cores de time) em todos os trechos.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
for v in videos/paulista/trechos/*.mp4; do
  case "$v" in
    *Paulista_E2_*) cal=assets/calibration/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.json ;;
    *) cal=assets/calibration/Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL.json ;;
  esac
  for s in prepare calibrate detect pose sheets reid; do
    echo "== $(date +%H:%M:%S) $v $s"
    $PY $R --video "$v" --calibration "$cal" "$s" > outputs/task4/last_stage.log 2>&1 || { tail -20 outputs/task4/last_stage.log; exit 1; }
    grep -vE "objc|Warning|warn" outputs/task4/last_stage.log | tail -2 || true
  done
done
echo DONE
