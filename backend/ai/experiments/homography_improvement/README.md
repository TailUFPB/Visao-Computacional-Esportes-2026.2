# Experimento isolado: homografia e projeção de jogadores

Resumo da entrega: `docs/relatorios/dupla2-thiago-marco/issue-20/issue-20-entregas-thiago.md`. Evidência pequena
versionada: `results/review_evidence.json`; os arquivos de vídeo/caches/pesos
citados abaixo são locais e não vêm no checkout. Os parâmetros escolhidos
estão em `selected_tracking.json`, sem depender das buscas rejeitadas.

## Acompanhamento v2 — leitura principal

Consulte `docs/relatorios/dupla2-thiago-marco/issue-20/issue-20-acompanhamento-jogadores-v2.md` para a configuração
escolhida, os dois comparativos e os limites. Os artefatos anteriores não foram
substituídos. `outputs/issue-20/paulista/tracking_v2/selection.json` congela os
parâmetros; `verify_tracking_v2.py` verifica os novos vídeos e caches.

Preparação das características adicionais do primeiro minuto:

```bash
.venv/bin/python experiments/homography_improvement/tracking_v2.py prepare
.venv/bin/python experiments/homography_improvement/cache_reid.py
.venv/bin/python experiments/homography_improvement/select_tracking_result.py
.venv/bin/python experiments/homography_improvement/tracking_v2.py render --name selected
```

O segundo trecho é isolado por `additional_tracking_clip.py`. Depois de extrair
o clipe `teste_20m_20m15s.mp4`, execute seus estágios nesta ordem: `prepare`,
`geometry`, `detect`, `pose`, `features`, `baseline`, `reference-sheets`,
`reid`, `track`, `render`. Cada estágio é um processo separado para liberar os
modelos entre execuções. Os IDs recomeçam em cada trecho.

Buscas de parâmetros são experimentos de desenvolvimento, não teste cego.
Os primeiros candidatos rejeitados foram produzidos durante a evolução do código;
a reprodução suportada do resultado escolhido usa a seleção e os hashes atuais.

## Novo teste: Paulista 3x3

Resultados e limites explicados em `docs/relatorios/dupla2-thiago-marco/issue-20/issue-20-paulista-resultados.md`.
Saídas separadas em `outputs/issue-20/paulista/`. Este teste não usa a seleção
manual de atletas dos experimentos antigos descritos abaixo.

```bash
# Preparação e inferência CPU, retomáveis com os caches existentes:
.venv/bin/python experiments/homography_improvement/paulista_pipeline.py prepare
.venv/bin/python experiments/homography_improvement/paulista_pipeline.py detect
.venv/bin/python experiments/homography_improvement/paulista_pipeline.py pose
# Calibração automática específica para área amarela e cesta à direita:
.venv/bin/python experiments/homography_improvement/paint_calibration.py --image outputs/issue-20/paulista/images/median.jpg --output outputs/issue-20/paulista/config/automatic_median.json
.venv/bin/python experiments/homography_improvement/line_refinement.py --image outputs/issue-20/paulista/images/median.jpg --calibration outputs/issue-20/paulista/config/automatic_median.json --output outputs/issue-20/paulista/config/refined.json
# Mesma inferência para as variantes comparadas:
.venv/bin/python experiments/homography_improvement/broadcast_replay.py
.venv/bin/python experiments/homography_improvement/assess_broadcast.py
.venv/bin/python experiments/homography_improvement/benchmark_broadcast_geometry.py
.venv/bin/python experiments/homography_improvement/benchmark_geometry.py
.venv/bin/python experiments/homography_improvement/test_broadcast.py
.venv/bin/python experiments/homography_improvement/verify_broadcast_artifacts.py
```

O replay regenera os vídeos MP4V. As conversões H264 entregues para reprodução
devem ser refeitas após mudanças no replay. A verificação de integridade não
certifica a qualidade das identidades ou da geometria.

## Experimentos anteriores: indoor e outdoor

Execução CPU, sem alterar `src/`, sem substituir as matrizes do Marco.
Saídas: `outputs/issue-20/improved/{indoor,outdoor}/`.

## Reproduzir

Na raiz, usando o ambiente existente:

```bash
.venv/bin/python experiments/homography_improvement/geometry.py
.venv/bin/python experiments/homography_improvement/evaluate_pipeline.py indoor --reuse
.venv/bin/python experiments/homography_improvement/evaluate_pipeline.py outdoor --reuse
.venv/bin/python experiments/homography_improvement/validate_holdout.py
.venv/bin/python experiments/homography_improvement/test_improvement.py
```

`--reuse` regenera métricas e vídeos a partir das trajetórias existentes. Para
reexecutar a associação com os mesmos dados, omita `--reuse`. As detecções e poses
brutas não são recalculadas nem sobrescritas. `cache_inference.py --help` descreve
a preparação/inferência para um experimento novo.

## Avaliação e limites

- Mesmos 300 frames e mesmas detecções nos cinco modos: baseline, geometria,
  elenco/bbox, elenco/pose e final suavizado.
- `annotations.json`: calibração e referências de linhas/arcos distintos dos
  pontos de ajuste. Seleção de calibração usa estas referências de desenvolvimento.
- `holdout.json`: checagem geométrica aos 20 segundos, fora do trecho inicial.
- `player_references.json`: amostra manual esparsa de identidades e contato dos
  pés. Foi usada durante o desenvolvimento: não é teste cego ou MOT completo.
- Inicialização dos seis atletas assistida manualmente. Não há substituição
  automática do elenco; seis IDs possíveis não provam seis identidades corretas.
- Metros são nominais, pois as quadras não foram medidas. Não interpretar como
  precisão centimétrica real. A extensão indoor de 14 m não é uma medição.
- Pose usada somente com dois tornozelos confiáveis e posição plausível;
  associação usa bbox, movimento e histograma de cor. Duplicatas próximas são
  suprimidas por IoU. Observações ausentes não são desenhadas como jogadores reais.
- Jitter é uma diferença de segunda ordem, também afetada por movimento real.
  Conferir junto ao erro de posição e ao atraso, nunca isoladamente.
- Pesos de pose: YOLO11n-pose, download oficial Ultralytics;
  https://docs.ultralytics.com/models/yolo11/ . RF-DETR reutiliza pesos locais.

`videos/comparison.mp4`: antes em cima, depois embaixo, ambos no mesmo novo
template métrico para isolar projeção; não é uma cópia do render antigo.
`videos/improved.mp4`: apenas resultado novo. Matrizes efetivamente escolhidas
estão em `config/selection.json`; `camera_to_world.json` é o candidato, não
necessariamente o selecionado. Outdoor mantém a matriz anterior após rejeitar o
candidato pior. Consulte `docs/relatorios/dupla2-thiago-marco/issue-20/issue-20-melhorias-validacao.md` para resultados.
