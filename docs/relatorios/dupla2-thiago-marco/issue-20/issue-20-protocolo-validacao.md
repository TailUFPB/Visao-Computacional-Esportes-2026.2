# Issue #20 — protocolo e estado da validação

> Registro histórico de setembro. Para o estado atual, consulte
> [a entrega de Thiago](issue-20-entregas-thiago.md). As pendências abaixo
> correspondem àquela etapa, não ao resultado mais recente.

Issue: [#20 — Melhorar a homografia (LPB + drones) e criar ferramenta de auxílio](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/20)

## Estado inicial verificado em 2026-09-29

- O GitHub atribui a issue a `Thiagouh` e `MarcoFilho1`; o título e os três critérios são os da Task 2.
- Este checkout está em `feature/validacao-pipeline/thiago-marco`, no commit local `b089b96`, um commit à frente do tracking branch e divergente de `origin/feature/pipeline-3x3`.
- O checkout contém calibradores manuais `scripts/homography_tuner.py`, `scripts/prepare_homography_points.py` e dados `assets/homografia_lpb.json` e `assets/homografia_outdoor.json`. O código de calibração de pontos/linhas/arcos (`src/homography/court_calibration.py`, `scripts/calibrate_3x3_court.py`) existe em `origin/feature/pipeline-3x3`, mas não nesta branch. Não misturar as duas árvores sem escolher uma base de desenvolvimento.
- Os vídeos outdoor `IMG_0114.MOV` e `IMG_0115.MOV` estão presentes. Os frames e JSONs LPB/outdoor existentes servem como calibração/visualização, mas não como conjunto de teste independente: seus pontos são os mesmos usados para calcular a homografia.
- Os JSONs de calibração apontam para caminhos absolutos de outra máquina. A avaliação deve usar coordenadas anotadas no mesmo sistema de pixels, sem assumir que esses caminhos locais existem.

## Ferramenta entregue neste checkout

`scripts/evaluate_homography.py` avalia uma H em referências manuais separadas. O arquivo de referência registra pixels da imagem, coordenadas verdadeiras na quadra em metros e os quatro cantos do template que ligam pixels de destino a metros. Com `--compare`, duas calibrações são avaliadas nos mesmos pontos. O relatório inclui média, mediana, RMSE, percentil 90, máximo e erro por ponto.

Uso após anotar o conjunto de referência:

```bash
.venv/bin/python scripts/evaluate_homography.py \
  --references assets/homography_references_lpb.json \
  --calibration assets/homografia_lpb.json \
  --compare assets/homografia_lpb_refinada.json
```

Se a correção de lente mudar o sistema de pixels, forneça também as mesmas
referências físicas anotadas na imagem corrigida:

```bash
.venv/bin/python scripts/evaluate_homography.py \
  --references assets/homography_references_drone_raw.json \
  --calibration assets/homografia_drone_raw.json \
  --compare assets/homografia_drone_undistorted.json \
  --compare-references assets/homography_references_drone_undistorted.json
```

O programa exige a mesma sequência de nomes e as mesmas coordenadas físicas
`court_m` nos dois conjuntos; `image_px` pode mudar para o frame corrigido.

O JSON de referência deve seguir este formato; `court_corners_m` e `target_court_corners_px` precisam descrever os mesmos quatro cantos na mesma ordem:

```json
{
  "scenario": "LPB",
  "source_image": "assets/frame_lpb_jogo12.png",
  "source_frame_index": 0,
  "source_size_px": [640, 360],
  "coordinate_space": "raw",
  "court_axis_convention": "x: meio da quadra -> linha de fundo (14 m); y: largura da quadra (15 m)",
  "court_corners_m": [[0, 0], [14, 0], [14, 15], [0, 15]],
  "target_court_corners_px": [[320, 10], [630, 10], [630, 357], [320, 357]],
  "references": [
    {"name": "intersecao-lance-livre-esquerda", "image_px": [0, 0], "court_m": [0, 0]}
  ]
}
```

Os valores de exemplo de `image_px` e `court_m` acima são marcadores de esquema, não medições. A geometria target mostrada é a meia quadra direita do template `assets/Background_2.png`; a convenção dos eixos deve ser confirmada para cada vídeo. Não executar a avaliação nem reportar resultados até substituir os marcadores por anotações verificadas.

## Protocolo de anotação e comparação

1. Use pontos identificáveis na quadra (interseções de linhas/arcos) que não estejam entre os correspondentes da calibração. Distribua as referências perto e longe da cesta e dos limites visíveis.
2. Registre um frame de origem, índice e resolução. Para câmera fixa, pontos correspondentes de frames distintos só são comparáveis quando o enquadramento não se moveu; inspecione a estabilidade antes de misturá-los.
3. Registre `court_m` pela geometria oficial e preserve a convenção/orientação do template em `court_corners_m`. A transformação dos quatro cantos é explícita para evitar supor escala isotrópica, rotação ou origem.
4. Compare baseline e refinamento no mesmo JSON de referências. Não compare erro de treino (os pontos usados para ajustar H) como se fosse reprojeção independente.
5. Para drone, mantenha dois conjuntos de coordenadas e H se avaliar correção de lente: ambos devem usar a mesma imagem corrigida ou bruta, nunca misturar sistemas. Use `coordinate_space` para identificar o conjunto e registre parâmetros de distorção/câmera junto à calibração antes de declarar ganho. O relatório diferencia caminho da imagem, frame e sistema de coordenadas.
6. Erro em metros avalia geometria. Não mede estabilidade temporal de jogadores nem qualidade do detector/tracker.

## Pendências objetivas

- Criar e revisar manualmente os JSONs de referência independentes para LPB e drone; os assets atuais não contêm essas anotações.
- Rodar a comparação baseline × refinada usando o mesmo conjunto de pontos e acrescentar os números/referências visuais à issue.
- Medir o ganho de correção de distorção para drone. Não há parâmetros intrínsecos anotados no checkout e a distorção não foi estimada nesta etapa.
- Decidir se a continuação será feita nesta branch (homografia manual fixa) ou em `origin/feature/pipeline-3x3` (calibração por pontos, linhas e arcos), pois as árvores têm bases e arquivos diferentes.
