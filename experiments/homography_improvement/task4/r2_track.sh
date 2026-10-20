#!/usr/bin/env bash
# Rodada 2: só tracking (features prontas) numa variante de time, com opções extras, e avaliação.
# Uso: r2_track.sh <time: pose|seg|rules> <params> <nome> "<opções extras do run_game>" <trecho> [...]
# Ex.: r2_track.sh pose splice_x1 splice_x1_c05 "--team-min-confidence 0.05" <trecho>
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
T=experiments/homography_improvement/task4
team=$1; params=$2; name=$3; extra=$4; shift 4
for stem in "$@"; do
  v=videos/paulista/trechos/$stem.mp4
  case "$stem" in
    Paulista_E2_*) cfg=experiments/homography_improvement/configs/paulista_e2.json ;;
    *) cfg=experiments/homography_improvement/configs/paulista_final.json ;;
  esac
  if [ "$team" = rules ]; then opts=(--variant r2rules); else opts=(--team-model "$team" --variant "r2$team"); fi
  log=outputs/task4/$stem/r2_track.log
  if grep -q '"reid_size": "x1_0"' "$T/r2_params/$params.json" && [ ! -f "outputs/task4/$stem/tracking_v2/reid_embeddings_x1.jsonl" ]; then
    $PY $R --config "$cfg" --video "$v" --params "$T/r2_params/$params.json" reid > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
  fi
  # shellcheck disable=SC2086
  $PY $R --config "$cfg" --video "$v" "${opts[@]}" $extra --params "$T/r2_params/$params.json" track --name "$name" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
  $PY $R --config "$cfg" --video "$v" "${opts[@]}" evaluate --names "$name" --references "$T/references/$stem.json" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
  echo "$(date +%H:%M:%S) $stem $name ok"
done
