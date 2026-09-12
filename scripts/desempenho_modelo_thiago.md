# Validação inicial do pipeline em vídeos 3x3

## Objetivo

Avaliar o comportamento do pipeline herdado da rotação 2026.1 em vídeos locais de basquete 3x3, observando principalmente:

- detecção de jogadores;
- tracking;
- detecção de pontos da quadra;
- homografia;
- segmentação;
- robustez a elementos visuais externos ao jogo;
- limitações de generalização dos modelos.

Os testes foram realizados em trechos curtos de 30 segundos para facilitar a comparação entre diferentes modelos.

## Resultado geral

Nenhum dos testes documentados gerou estatísticas de jogadores. Embora os
detectores tenham produzido detecções e o tracking tenha sido inicializado, o
detector de pontos da quadra não forneceu keypoints suficientes para calcular a
homografia. Sem homografia, os pontos dos jogadores não podem ser projetados
para a quadra e o pipeline não registra métricas espaciais.

Portanto, os vídeos anotados servem apenas para a inspeção visual de detecção e
tracking; eles não comprovam estatísticas de posição, distância, mapa de calor
ou eventos. A investigação seguinte deve concentrar-se na compatibilidade dos
modelos de keypoints e do template de homografia com as transmissões 3x3.

---

## Jogo11_IMPERIAL_vs_MNC

### Trecho utilizado

- Intervalo: 05:30 até 06:00
- Duração: 30 segundos
- Aproximadamente 900 frames

### Problemas observados nos vídeos

- A imagem possui qualidade relativamente baixa e apresenta borramento em alguns momentos.
- Detecção de jogadores ao fundo pertencentes a jogo secundário da quadra.
- No início do vídeo há uma logo grande sobreposta no centro da imagem, motivo pelo qual os testes foram deslocados para um trecho posterior. É algo que precisaremos tratar.
- Os arremessos não foram detectados por nenhum modelo da rotação passada e nem a bola. Pelo e-bard, sim.
- Os jogadores são acompanhados visualmente durante boa parte do vídeo, mas há
  perdas pontuais de identidade. Como não houve homografia, este resultado não
  produziu estatísticas de trajetória ou de posição em quadra.

#### Tracking

- O pipeline original dependia de um `BoTSORTTracker`, mas essa implementação não estava disponível no código migrado.
- Foi necessário adaptar o detector para utilizar o `ByteTrackTracker` existente no projeto.
- Essa mudança permitiu continuar os testes, mas significa que o comportamento do tracking não é exatamente o mesmo da rotação anterior.

#### Detecção da quadra

Foram testados os seguintes modelos:

- `yolo26m-court-v4.pt` (keypoints da quadra)
- `yolo26m-court-v7.pt` (keypoints da quadra)
- `yolo26m-court-v8.pt` (keypoints da quadra)
- `yolo26m-court-v8a.pt` (keypoints da quadra)
- `yolo26l-court-v1a-teste.pt` (keypoints da quadra)
- `rfdetr-m-basketball` (detecção de jogadores)
- `yolo26m-seg` (segmentação)
- `BODD_yolov8n_0001` (modelo E-BARD)

O principal problema observado foi a ausência de keypoints suficientes da
quadra para formar a homografia. Consequentemente, em nenhum dos vídeos
avaliados houve estatísticas geradas pelo pipeline.
