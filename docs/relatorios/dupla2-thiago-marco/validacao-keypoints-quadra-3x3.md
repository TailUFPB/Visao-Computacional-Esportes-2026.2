# Validação dos keypoints de quadra no cenário 3x3

## Objetivo e escopo

Esta validação verificou se os detectores de keypoints de quadra herdados do
projeto 5x5 poderiam ser reutilizados diretamente no cenário 3x3. O frame
avaliado foi `frames/homography/lpb.jpg`, extraído de vídeo LPB 3x3.

O foco foi a qualidade geométrica dos landmarks previstos no frame, e não
apenas a quantidade de keypoints retornados. Não houve alteração no pipeline
de homografia durante estes testes.

## Checkpoints e artefatos

Foram comparados os seguintes pesos, localizados em
`models/pesos-modelos/rotacao-passada/points-detection/`:

- `yolo26m-court-v4.pt`
- `yolo26m-court-v7.pt`
- `yolo26m-court-v8.pt`
- `yolo26m-court-v8a.pt`
- `yolo26l-court-v1a-teste.pt`

As imagens anotadas, comparações e CSVs estão em `outputs/court_keypoints/`,
especialmente em `lpb/`, `comparisons/lpb/`, `recovery_tests/lpb/` e
subpastas relacionadas. A referência visual dos landmarks esperados a partir
do template de quadra está em `outputs/court_keypoints/landmarks/`.

## Testes realizados

1. Baseline com threshold permissivo.
2. Variação dos thresholds de confiança. Em um dos testes, `confidence=0.3`
   produziu zero keypoints. Com `confidence=0.1`, surgiram mais pontos — por
   exemplo, 11 para o `v8a` —, mas vários estavam em posições geometricamente
   incorretas.
3. Comparação dos cinco checkpoints no mesmo frame LPB.
4. Inferência com `imgsz=640`, `imgsz=960` e `imgsz=1280`.
5. Inferência com flip horizontal.
6. Combinações de flip horizontal e resolução de inferência.
7. Separação entre o threshold da detecção da pose/quadra e o threshold dos
   keypoints, para avaliar os dois filtros de forma independente.
8. Renderização dos landmarks esperados do template de quadra, para comparar
   a previsão com as posições geométricas corretas das interseções e demais
   landmarks.

## Resultado e interpretação

Nenhum checkpoint apresentou localização consistentemente precisa dos
landmarks no frame LPB 3x3. Reduzir o threshold aumentou a quantidade de
keypoints retornados, mas também permitiu previsões incorretas. Aumentar a
resolução e testar flip horizontal não corrigiram o problema geométrico de
forma consistente.

Os modelos conseguem produzir keypoints em alguns casos, porém as posições
previstas frequentemente não correspondem às interseções ou landmarks
esperados da quadra. Portanto, o gargalo principal observado não parece ser a
homografia do OpenCV, mas a qualidade dos pontos de origem fornecidos pelo
detector.

Os arquivos `.pt` avaliados são detectores de landmarks da quadra; eles não
são a homografia. A etapa de homografia associa IDs de landmarks aos pontos do
template e usa `cv2.findHomography` para estimar a matriz. Assim, mesmo quando
`cv2.findHomography` produz uma matriz com keypoints incorretos, a
transformação resultante não representa corretamente a quadra.

## Possível melhoria futura: fine-tuning para 3x3

Uma continuação possível é fazer fine-tuning de um detector de keypoints com
frames 3x3 LPB e outdoor anotados. O ponto de partida deve ser,
preferencialmente, um checkpoint existente, e não um treinamento do zero.

Inicialmente, é interessante preservar a mesma convenção de IDs dos
landmarks para manter a compatibilidade com `HomographyStep` e `dst_homo`.
Os conjuntos de treino e validação devem ser separados por vídeo: frames quase
idênticos de um mesmo trecho não devem aparecer nos dois conjuntos.

Essa melhoria **não será implementada nesta task**. Primeiro será concluída a
calibração/homografia manual exigida pela issue e a validação do pipeline
outdoor.

## Próximos passos

1. Fazer a calibração manual da homografia em um frame LPB usando
   `scripts/prepare_homography_points.py`.
2. Validar visualmente a transformação.
3. Repetir o processo com `IMG_0107.MOV`.
4. Comparar LPB x Outdoor.
5. Rodar `scripts/test_stats.py` no vídeo outdoor.
6. Documentar como a imprecisão do detector automático de landmarks afeta a
   homografia do pipeline.
