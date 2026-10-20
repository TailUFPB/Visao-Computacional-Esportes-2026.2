#!/usr/bin/env bash
# Rodada 2: roda as variantes de time e de tracking nos trechos dados e avalia na referência de cada um.
# Uso: bash experiments/homography_improvement/task4/r2_run.sh "<times>" "<params>" <trecho> [...]
#   times: lista entre rules, pose, seg   params: lista de nomes em task4/r2_params/
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/homography_improvement/run_game.py
T=experiments/homography_improvement/task4
teams=$1; params=$2; shift 2
for stem in "$@"; do
  v=videos/paulista/trechos/$stem.mp4
  case "$stem" in
    Paulista_E2_*) cfg=experiments/homography_improvement/configs/paulista_e2.json ;;
    *) cfg=experiments/homography_improvement/configs/paulista_final.json ;;
  esac
  log=outputs/task4/$stem/last_stage.log
  run() { $PY $R --config "$cfg" --video "$v" "$@" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }
  for team in $teams; do
    echo "== $(date +%H:%M:%S) $stem $team"
    if [ "$team" = rules ]; then
      opts=(--variant r2rules)
      [ -f "outputs/task4/$stem/tracking_v2_r2rules/features.jsonl" ] || run "${opts[@]}" features
    else
      opts=(--team-model "$team" --variant "r2$team")
      [ -f "outputs/task4/$stem/cache/teams_$team.jsonl" ] || run "${opts[@]}" teams
      [ -f "outputs/task4/$stem/tracking_v2_r2$team/features.jsonl" ] || run "${opts[@]}" features
    fi
    names=()
    for p in $params; do
      run "${opts[@]}" --params "$T/r2_params/$p.json" track --name "$p"
      names+=("$p")
    done
    run "${opts[@]}" evaluate --names "${names[@]}" --references "$T/references/$stem.json"
  done
done
echo DONE
