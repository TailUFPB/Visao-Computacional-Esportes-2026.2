# Validação do Pipeline — Dupla 2 (MARCO)

## Ajuste necessário para executar o pipeline

O código migrado importava uma classe inexistente:

```text
ImportError: cannot import name 'BoTSORTTracker' from 'trackers'
```

O repositório possui `ByteTrackTracker` em `src/trackers/bytetrack_tracker.py`.
O `RFDETRDetector` foi ajustado para utilizar essa implementação e converter
as detecções para o formato esperado pelo tracker.

Também foi necessário executar o script com a raiz e `src` no caminho de
importação:

```bash
env PYTHONPATH=.:src uv run python scripts/test_stats.py ...
```

## Jogo 12 — `Jogo12_OLIMPO_vs_MANÍACOS.mp4`

### Comando

```bash
env PYTHONPATH=.:src uv run python scripts/test_stats.py \
  --video "videos/Jogo12_OLIMPO_vs_MANÍACOS.mp4" \
  --detector-weights "models/detector/rfdetr-m-basketball.pth" \
  --court-weights "models/court_keypoint/yolo26l-court-v1a-teste.pt" \
  --template "assets/dst_homo.json" \
  --max-frames 300 \
  --output-csv "outputs/stats/jogo12_stats_summary.csv"
```

### Resultado

- Frames processados: 300 de 17.161
- Detecções totais: 3.220
- Keypoints da quadra: 0 nos diagnósticos registrados
- Homografia `OK`: 0 frames (0,0%)
- Homografia `NONE`: 300 frames (100,0%)
- Jogadores registrados nas estatísticas: 0
- Código de saída: 0

A detecção de jogadores foi executada mas o detector de keypoints não
encontrou pontos suficientes pra construir a homografia, por
nenhuma estatística foi registrada mas os jogadores estao sendo detectados com uma boa precisão

## Jogo 15 — `Jogo15_ICP_vs_FÚRIA.mp4`

### Resultado

- Frames processados: 300 de 16.321
- Detecções totais: 2.987
- Keypoints da quadra: 0 nos diagnósticos registrados
- Homografia `OK`: 0 frames (0,0%)
- Homografia `NONE`: 300 frames (100,0%)
- Jogadores registrados nas estatísticas: 0
- Código de saída: 0

O comportamento foi parecido com o jogo anterior, o detector de jogadores
produziu detecções, mas a quadra não foi localizada e as estatísticas não
foram geradas

## Componentes avaliados

- Ambiente e dependências: funcionaram com Python 3.12.
- Importação do pipeline: corrigida e funcionando.
- Detector de jogadores RF-DETR: produziu detecções nos dois vídeos.
- Tracker: foi inicializado sem erro; o registro estatístico de jogadores não
  ocorreu porque a homografia permaneceu indisponível.
- Detector de keypoints da quadra: não produziu keypoints nos 300 frames de
  nenhum vídeo.
- Homografia: não obtida.
- Pose, classificação dos times e detecção de arremessos: não avaliadas
  diretamente por `test_stats.py`.

## Avisos não bloqueantes

Durante a execução apareceram avisos sobre bibliotecas duplicadas do OpenCV e
PyAV, atualização do Albumentations, configuração do Ultralytics e
depreciação do `ByteTrack`. Nenhum deles interrompeu os testes.

## Conclusão

O smoke test executou 300 frames de dois vídeos com código de saída 0 e
confirmou detecções de jogadores. Porém o pipeline herdado não obteve
keypoints da quadra nem homografia, impedindo a geração de estatísticas. O
próximo ponto técnico a investigar é a compatibilidade do modelo de keypoints
com as transmissões 3x3 e com o template de homografia utilizado.
