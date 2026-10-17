# Homografia Manual Fixa e Refinamento Visual — Dupla 2

**Dupla:** Thiago Lorhan & Marco Filho

**Issues relacionadas:** [#14 — Calibração da quadra 3x3](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/14) e [#17 — Teste pipeline com vídeo outdoor](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/17)

**Branch:** `feature/validacao-pipeline/thiago-marco`

**Escopo:** ferramenta e validação isoladas; o pipeline automático de homografia não foi alterado.

---

## 1. Contexto e objetivo

Os detectores automáticos de landmarks de quadra não localizaram pontos 3x3
com geometria consistente na LPB. Para avaliar a projeção dos jogadores sem
depender dessa detecção por frame, foi criado um fluxo de homografia manual
fixa para vídeos de câmera estática.

O objetivo foi ajustar visualmente correspondências entre um frame de câmera e
o template tático, gerar uma única matriz de homografia e reutilizá-la ao longo
do vídeo. O resultado visual da projeção deve ser avaliado separadamente da
estabilidade do tracking dos jogadores.

---

## 2. Componentes adicionados

### `scripts/homography_tuner.py`

Interface interativa para criar ou refinar correspondências manuais. Ela mostra
a projeção sobre a imagem da câmera e permite ajustar os pontos de origem e de
destino até que as linhas do template coincidam visualmente com a quadra real.
O JSON salvo preserva `imagem_original`, `imagem_target`, `pontos_original`,
`pontos_target`, matriz, inliers e erros de reprojeção.

O ajuste visual permitiu obter, em imagens de referência, uma sobreposição das
linhas muito próxima da quadra real. Isso é evidência visual da calibração do
frame usado; não mede por si só o erro das posições projetadas dos jogadores em
toda a área de jogo.

### `scripts/test_manual_homography_video.py`

Validador de vídeo que:

1. carrega as correspondências manuais do JSON;
2. calcula `H` uma vez com `cv2.findHomography(..., cv2.RANSAC, 5.0)`;
3. reutiliza essa mesma `H` em todos os frames;
4. detecta jogadores com RF-DETR e projeta o ponto inferior central de cada
   bounding box no minimapa;
5. cria saída versionada para não sobrescrever execuções anteriores.

Portanto, nesse fluxo a homografia não oscila entre frames: qualquer variação
temporal observada nos pontos projetados não é causada por uma nova estimativa
de `H` a cada frame.

---

## 3. Limites conhecidos

- A calibração é apropriada apenas enquanto a câmera permanecer fixa e no mesmo
  enquadramento do frame usado para marcar os pontos.
- Um bom alinhamento visual das linhas não substitui a validação espacial em
  regiões próximas e distantes da cesta.
- A projeção usa o ponto inferior da bounding box como aproximação do contato
  do jogador com o piso. Erros de detecção, bounding box e associação de track
  afetam diretamente a coordenada no minimapa.
- A ferramenta não substitui o `HomographyStep` automático; ela serve para
  validar separadamente uma homografia estática e o efeito do tracking.

---

## 4. Próxima validação recomendada

1. Selecionar referências da quadra que não foram usadas no ajuste e medir o
   erro de reprojeção perto e longe da cesta.
2. Manter a matriz fixa durante cada experimento de câmera estática.
3. Registrar as trajetórias projetadas brutas por `track_id` antes de aplicar
   qualquer filtro.
4. Comparar filtros temporais nas trajetórias, sem alterar a matriz nem o
   pipeline principal.
