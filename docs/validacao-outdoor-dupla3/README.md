# Teste do pipeline no vídeo outdoor — Dupla 3

Issue #18. Rodar o pipeline herdado no vídeo outdoor do dataset externo
(Nagoya University, pasta `Outdoor/top` do Drive) e comparar com os vídeos
indoor da LPB testados na issue #7.

- **Data:** 23/09/2026
- **Máquina:** macOS (Apple Silicon), CPU/MPS, sem GPU NVIDIA
- **Vídeo:** `IMG_0115.MOV`, 3840x2160, 29,98 fps, 11827 frames (6 min 34 s)
- **Frames processados:** 300, conforme o teste rápido da issue

## Resumo

Atenção para não ler este relatório como "a homografia não funciona". São
**dois caminhos diferentes**, e o resultado é oposto em cada um:

| Caminho | Como monta a homografia | Resultado |
|---|---|---|
| `test_stats.py` (pipeline herdado) | keypoints detectados pelo modelo de quadra, frame a frame | **0% dos frames**, nos dois cenários |
| `apply_fixed_homography.py` (issue #15) | pontos marcados à mão uma vez, câmera fixa | **funciona nos dois vídeos** |

Rodando o `test_stats.py` no outdoor, o resultado é o **mesmo** do indoor: o
modelo de keypoints não detecta nada, a homografia não sai e nenhuma
estatística é produzida. Mudar para um vídeo outdoor de 4K, com a quadra
isolada e bem iluminada, não resolveu — o problema não é qualidade de imagem,
é o modelo ter sido treinado em quadra cheia de 5x5.

Pelo caminho da homografia fixa, a quadra encaixa e os jogadores são
projetados corretamente na quadra tática nos dois vídeos. Está nos vídeos
`outputs/homography/comparacao/lpb_antes_depois.mp4` e
`drone_antes_depois.mp4`, e no relatório da issue #15, em
[`docs/calibracao-3x3-dupla3/`](../calibracao-3x3-dupla3/README.md).

| Etapa | Indoor (LPB, issue #7) | Outdoor (`IMG_0115`) |
|---|---|---|
| Detecção de jogador | funciona | funciona |
| Tracking (BoTSORT) | funciona | funciona |
| Detecção de quadra pelo modelo | 0 keypoints em 300 frames | **0 keypoints em 300 frames** |
| Homografia no `test_stats.py` | 0% dos frames | **0% dos frames** |
| Homografia fixa, marcada à mão | funciona, erro ~8 cm | funciona, erro ~11 cm |
| Estatísticas / heatmap do `test_stats.py` | não produzidos | **não produzidos** |
| Velocidade | 1,9 a 2,5 fps | 2,4 fps |

A calibração manual, aliás, sai melhor no outdoor que na LPB: a quadra é
isolada, as linhas não se confundem com as de outros esportes e todos os
cantos aparecem no frame.

## A homografia fixa funciona nos dois vídeos

Para não deixar dúvida, o mesmo trecho de 300 frames pelo caminho da
homografia fixa:

| | LPB (`Jogo5`) | Outdoor (`IMG_0115`) |
|---|---|---|
| Erro de reprojeção | ~8 cm | ~11 cm |
| Linhas do template sobre a quadra | encaixam | encaixam |
| Jogadores projetados na quadra tática | sim | sim |
| Detecções classificadas dentro da quadra | 48,1% | 51,6% |

O resto (público, banco, gente na grama) cai fora da quadra e é justamente o
que o filtro por área precisa descartar. Os vídeos lado a lado, antes e
depois, estão em `outputs/homography/comparacao/`.

O que **não** existe ainda é a ponte entre essa homografia e o `StatsStep`:
nada de heatmap, distância ou velocidade sai por esse caminho, só a projeção.
É o item 1 dos pontos de melhoria.

## Comando

Os três defeitos de ambiente relatados na issue #7 **continuam sem correção**,
então o comando da issue não roda como está escrito. O que funciona:

```sh
PYTHONPATH=. uv run python scripts/test_stats.py \
    --video videos/IMG_0115.MOV --max-frames 300 --no-display \
    --detector-weights models/detector/rfdetr-m-basketball.pth \
    --court-weights models/court_keypoint/yolo26m-court-v8a.pt \
    --output-csv outputs/stats/outdoor_IMG_0115.csv
```

- Sem `PYTHONPATH=.`, morre em `ModuleNotFoundError: No module named 'src'`.
- Sem `--detector-weights`, procura os pesos em `models/rfdetr-m-basketball.pth`, e o README manda baixar em `models/detector/`.

Log completo em `outputs/tests/outdoor_IMG_0115.txt`.

## Resultado

```
  PIPELINE TEST REPORT
  Frames processed      : 300
  Total time            : 126.74s  (2.4 fps avg)
  Homography OK         : 0  (0.0%)
  Homography NONE       : 300  (100.0%)
  Total detections      : 5479

  RELATÓRIO DE ESTATÍSTICAS DOS JOGADORES
  [AVISO] Nenhuma estatística foi registrada.
```

O diagnóstico é igual em todos os frames:

```
[DIAG] keypoints=0    matched_pairs=0    need>=4  H=NONE
```

`tracked players=0` em todos os frames, apesar das 5479 detecções. Não é falha
de tracking: o `PlayerHeatmapTracker` só registra um jogador quando tem
posição de mundo, e a posição de mundo depende da homografia. Sem homografia,
o CSV (`--output-csv`) não é gerado.

## O que funcionou

**Detecção e tracking.** 5479 detecções em 300 frames, cerca de 18 por frame.
Mesma ordem do indoor (17 a 20 por frame), com a mesma ressalva: num 3x3 há 6
jogadores em quadra, e o excedente é quem está fora dela. No outdoor são as
pessoas na grama, nas mesas ao lado e na passagem ao fundo. O recorte por área
de quadra continua faltando no pipeline — e é o que a correção da issue #15
resolve para o caminho de homografia fixa (função `court_region`).

**Velocidade.** 2,4 fps, dentro da faixa do indoor, mesmo o vídeo sendo 4K
(3840x2160 contra 1280x720). O detector redimensiona a entrada, então a
resolução do vídeo quase não muda o custo. Nessa taxa, os 6 min 34 s
completos do vídeo levariam por volta de 1 h 20 min nesta máquina.

## O que quebrou

**Detecção de quadra: 0 keypoints, 300 de 300 frames.** Mesmo com a quadra
inteira visível, pintada de azul, com linhas brancas limpas e sem oclusão —
condição muito melhor que a da LPB. Confirma que o modelo não generaliza para
meia quadra 3x3, e que a hipótese da issue #7 não era um problema dos vídeos
indoor.

**A escala das estatísticas está fixada em quadra cheia.** Duas linhas do log
mostram isso:

```
[PlayerHeatmapTracker] Auto-detected court bounds: 300.0 x 161.0 (template units)
[StatsStep] Calibrated scale: 10.71 pixels/meter (using length=28.0m)
```

Os 28 m são de quadra 5x5 inteira. Numa meia quadra 3x3 (15 x 11 m), toda
distância, velocidade e heatmap sairiam com escala errada, mesmo que a
homografia funcionasse. Isso precisa virar parâmetro antes de qualquer
estatística de 3x3 valer.

## Comparação com o indoor

| item | Indoor (LPB, `Jogo1`/`Jogo5`) | Outdoor (`IMG_0115`) |
|---|---|---|
| Resolução | 1280x720 | 3840x2160 |
| Câmera | lateral, alta, fixa | elevada atrás da quadra, fixa |
| Quadra no enquadramento | parcial; um canto do garrafão fica fora do frame | inteira, com folga |
| Piso | linhas de basquete, futsal e handebol sobrepostas | só a quadra 3x3, sem ambiguidade |
| Cesta | suspensa, quase de perfil, difícil de localizar | poste visível atrás da linha de fundo |
| Pontos confiáveis para calibrar | 4 (só os cantos do garrafão) | 8, distribuídos pela quadra |
| Erro da calibração manual | ~8 cm | ~11 cm |
| Keypoints do modelo de quadra | 0 | 0 |
| Pessoas fora de quadra detectadas | banco, comissão, arquibancada | pessoas na grama, mesas, passagem |

O outdoor é claramente melhor para calibrar: a quadra é isolada, as linhas são
únicas e todos os cantos aparecem. A LPB é melhor em um ponto só, o de reuso:
a câmera fica no mesmo lugar entre jogos do mesmo torneio, então uma
homografia serve para vários jogos; no dataset externo cada gravação é um
posicionamento novo.

## Pontos de melhoria

1. **O pipeline não tem como usar uma homografia calibrada à mão.** O `HomographyStep` só monta H a partir dos keypoints do modelo. Enquanto isso não mudar, `test_stats.py` vai dar 0% em qualquer vídeo 3x3, com ou sem calibração. O caminho alternativo que usamos está em `scripts/apply_fixed_homography.py`.
2. **`StatsStep` com 28 m fixos** — precisa aceitar as medidas da meia quadra 3x3 (15 x 11 m).
3. **Filtro por área de quadra** antes de contar jogador, nos dois cenários.
4. **Os três defeitos de ambiente da issue #7** seguem abertos: `trackers` fora das dependências, `PYTHONPATH` e o caminho padrão dos pesos.
5. **Ids de classe do detector deslocados em 1** em `src/detectors/players/classes.py`, descrito no relatório da issue #15. Afeta a contagem de jogador e a detecção de arremesso.

## Como reproduzir

```sh
PYTHONPATH=. uv run python scripts/test_stats.py \
    --video videos/IMG_0115.MOV --max-frames 300 --no-display \
    --detector-weights models/detector/rfdetr-m-basketball.pth \
    --court-weights models/court_keypoint/yolo26m-court-v8a.pt
```
