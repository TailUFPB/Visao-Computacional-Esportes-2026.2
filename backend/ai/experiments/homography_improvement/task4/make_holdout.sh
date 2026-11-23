#!/usr/bin/env bash
# Rodada 2: 4 trechos novos de 60 s (2 por partida) para teste cego, a 15 fps,
# com a mesma inferência dos trechos da rodada 1. As referências desses trechos
# são anotadas antes de rodar qualquer tracking.
# Uso: bash experiments/homography_improvement/task4/make_holdout.sh [<partida>:<início s> ...]
#      sem argumentos: os 4 trechos da rodada 2.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC=videos/paulista/limpas
DST=videos/paulista/trechos
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
mkdir -p "$DST" outputs/task4
specs=("$@")
[ ${#specs[@]} -gt 0 ] || specs=(Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB:130 Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB:340
                                 Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL:115 Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL:290)
for spec in "${specs[@]}"; do
  name=${spec%%:*}; start=${spec##*:}
  v="$DST/${name}_${start}s.mp4"
  [ -f "$v" ] || ffmpeg -v error -y -ss "$start" -t 60 -i "$SRC/$name.mp4" -vf fps=15 -an -c:v libx264 -crf 18 "$v"
  cal=assets/calibration/$name.json
  for s in prepare calibrate detect pose sheets reid; do
    echo "== $(date +%H:%M:%S) $v $s"
    $PY $R --video "$v" --calibration "$cal" "$s" > outputs/task4/last_stage.log 2>&1 || { tail -20 outputs/task4/last_stage.log; exit 1; }
  done
done
echo DONE
