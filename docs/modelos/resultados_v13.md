# Resultados no dataset v13 (25/11/2026)

A v13 reúne as anotações do João Vitor, do Carlos e do Pedro. O código está
na branch `feature/enterrada-rebote` (commits 01aa60d, b8fae98 e 1398137). Os
detalhes ficam em [arremesso.md](arremesso.md), seção "Dataset v13", e em
[rebote.md](rebote.md).

## O que tem no dataset

| | v12 | v13 |
|---|---|---|
| Jogos | 27 | 32 |
| Jogos com tipo em todo arremesso | 21 | 30 |
| Arremessos | 917 | 1035 |
| Rebotes (com posse marcada) | 313 (132 nos jogos usados no treino) | 361 (165) |
| Clipes sem arremesso | 4919 | 5685 |

Os arremessos com tipo se dividem em 594 de média e longa distância, 252
bandejas, 129 lances livres e 15 enterradas.

**Como as três cópias foram juntadas:**
- **Da cópia do Pedro vieram:**
  - os jogos novos LPB1_Jogo9, LPB2_Jogo3, LPB2_Jogo6, LPB2_Jogo8 e LPB3_Jogo4;
  - os tipos preenchidos e as correções no LPB1_Jogo13, LPB1_Jogo3, LPB3_Jogo1, PAU3x3_Etapa2 e PAU3x3_Final;
  - a remoção de duplicados que o Carlos tinha feito no LPB1_Jogo3, LPB3_Jogo6b e LPB3_Jogo8;
  - o cache de bola do LPB1_Jogo11.
- **O LPB1_Jogo14** ficou com a reanotação de 24/11, mais nova que a da cópia do Pedro.
- **O LPB1_Jogo12** ficou com a versão do Carlos. A cópia do Pedro trazia de
  volta 70 clipes do cache antigo desse jogo, e 59 deles apontam para
  tracks que não existem no cache atual.
- **O LPB2_Jogo1 e o LPB3_Jogo3** vieram da nossa cópia, porque não estavam na do Pedro.

## Detecção de arremesso: pose + aro

A medida é por evento: mesmo jogador, até 1 s do release. A validação deixa
um jogo de fora por vez, nos 30 jogos com tipo. Os limiares são pose 0,97 e
aro 0,7.

| Detector | Precisão | Recall | F1 | Lances livres | Enterradas | Bandejas | Média/longa |
|---|---|---|---|---|---|---|---|
| Só pose (melhor limiar, 0,95) | 0,44 | 0,37 | 0,40 | 65/129 | 2/15 | 41/252 | 257/594 |
| Pose + aro, candidatos punho + posse (como na v12) | 0,57 | 0,47 | 0,52 | 86/129 | 9/15 | 106/252 | 264/594 |
| **Pose + aro, punho + posse + braço erguido** | **0,55** | **0,52** | **0,53** | **103/129** | **9/15** | **109/252** | **289/594** |

Na v12, com 21 jogos, o melhor resultado era P 0,61, R 0,45 e F1 0,52, com
70 de 106 lances livres.

**O que mudou: o candidato pelo braço erguido.**
- **O problema:** 33 dos 129 lances livres tinham um episódio de bola perto
  do aro, mas o arremessador não estava entre os candidatos. O candidato
  por posse depende da bola detectada na mão dele, e no 1,5 s antes do
  episódio o cache tem de 0 a 4 detecções de bola, geralmente longe do
  arremessador.
- **A solução:** os 2 jogadores que mais erguem os dois punhos acima da
  cabeça nos 2 s antes do episódio também viram candidatos. Isso não
  depende da bola, e quem espera o rebote fica de braço baixo.
- **O efeito:** os lances livres com o arremessador fora dos candidatos
  caíram de 33 para 5. Nos arremessos de média e longa distância, caíram de
  135 para 52.

## Tipo, com o arremesso já detectado

| Tipo | Precisão | Recall | F1 |
|---|---|---|---|
| Média/longa distância | 0,90 | 0,82 | 0,86 |
| Bandeja | 0,66 | 0,81 | 0,73 |
| Lance livre | 0,95 | 0,93 | 0,94 |
| Enterrada | 0 | 0 | 0 (0 de 15) |

## Rebote

O detector de rebote só procura rebote de 0,5 a 5 s depois de um
arremesso. Por isso ele foi medido com dois contextos de arremesso:
- o modelo de produção (v3), que é o pipeline real;
- os arremessos rotulados (oráculo), que mostram o teto do detector com o
  contexto perfeito.

A avaliação usa os jogos de validação LPB1_Jogo11, 12 e 7, que somam 36
rebotes.

| Contexto de arremesso | Validação cruzada (P / R / F1) | Jogos de validação | Rebotes com arremesso detectado antes |
|---|---|---|---|
| Modelo de produção (v3) | 0,13 / 0,17 / 0,15 | 1 de 36 (F1 0,04) | 6 de 36 |
| Detector pose + aro (pose 0,97 + aro 0,7) | 0,17 / 0,21 / 0,18 | 2 de 36 (F1 0,08) | 13 de 36 |
| Arremessos rotulados (oráculo) | 0,22 / 0,27 / 0,24 | 6 de 36 (F1 0,17) | 32 de 36 |

Na v12 eram 0 de 36 com o v3 e 4 de 36 com o oráculo.

O contexto pose + aro ajuda pouco porque o detector de arremesso vai mal
justamente nos jogos de validação. Nesses jogos, ele dispara só 46 vezes
para 129 arremessos rotulados.

## Conclusões

- **Lance livre melhorou bastante:** de 86 para 103 de 129 na detecção, e
  F1 0,94 no tipo. Dos 26 que faltam, 22 não geram episódio, porque o
  cache de tracks quase não tem a bola perto do aro. Para pegar esses
  casos, seria preciso rodar o detector de bola no jogo todo.
- **Enterrada continua sem solução.** O detector do aro acha 9 de 15, mas o
  tipo erra todas, que viram bandeja. Testei um classificador só para
  enterrada × bandeja e ele não serve: no melhor ponto acha 5 de 12 ao
  custo de 17 bandejas. Com 15 exemplos, o caminho é anotar mais enterradas
  e usar um recorte do aro na resolução original. Hoje há vídeo local para
  12 das 15.
- **Rebote:** no pipeline real, o gargalo é o detector de arremesso. Com o
  v3, 650 das 953 janelas de rebote ficam sem arremesso detectado antes, e
  com o pose + aro são 484. Com o contexto perfeito, o modelo acerta só 6
  de 36. Próximos passos:
  - subir o recall do arremesso com a bola detectada num recorte do aro;
  - marcar a posse nos cerca de 158 rebotes antigos sem posse;
  - criar features de bola depois do aro: quem fica com a bola quando ela
    sai da região do aro.
- **Os números são levemente otimistas:** os limiares foram escolhidos nos
  mesmos dados fora da amostra.
- **Nada disso está em produção.** O pipeline continua com o `shot_gbm` v3.

## Pendências

- Subir `backend/ai/data/shooting/` para o Drive em `datasets/shooting/v13/`.
- Faltam posses de rebote nos jogos do Pedro: 3 no LPB1_Jogo9 e 9 no LPB2_Jogo6.
- Faltam tipos em dois jogos: o LPB3_Jogo6b tem 3 de 12 e o LPB3_Jogo8 tem
  4 de 33. Por isso eles ficaram fora da avaliação de tipo.
- Os vídeos locais estão ambíguos:
  - o LPB2_Jogo6 e o LPB3_Jogo6b apontam para `Jogo6_MCS_vs_BASQUETE PB.mp4`;
  - o LPB2_Jogo8 e o LPB3_Jogo8 apontam para `Jogo8_IFPB_vs_BSL.mp4`.
