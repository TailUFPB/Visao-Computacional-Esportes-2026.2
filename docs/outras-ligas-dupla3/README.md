# Teste do pipeline em vídeos de outras ligas — Dupla 3

Issue #21. Rodar o pipeline 3x3 (`main_3x3.py`) em partidas de fora da LPB e
comparar com a LPB. Foram usadas duas partidas do Campeonato Paulista 3x3.

- **Data:** 08 a 10/10/2026
- **Máquina:** Linux, NVIDIA RTX 4050 Laptop (6 GB)
- **Branch:** `feature/prep-video/joao-sarah`, com a `feature/pipeline-3x3` incorporada por merge
- **Estado:** download, limpeza, calibração, execução, anotação, métricas e
  conferência da homografia feitos nas três partidas.

## Resumo

O pipeline se comporta fora da LPB como dentro dela. Com o calibrador de
pontos, linhas e arcos (`scripts/calibrate_3x3_court.py`), a homografia deixou
de ser o gargalo: as partidas foram calibradas em poucos minutos, com erro na
mesma faixa da LPB. Detecção de pessoas (93–95% de recall) e acerto de time
(cerca de 80%) também ficam no mesmo nível nas três partidas. O ponto fraco é
a **classe árbitro**, que depende do uniforme e, na Etapa Final, derruba a
**separação de times** se não for tratada (`--color-groups 3`). O excesso
de arremessos aparece igualmente na LPB, e a contagem alta de IDs vem
principalmente das emendas do vídeo limpo.

| | LPB Jogo8 | Paulista Etapa 2 | Paulista Etapa Final |
|---|---|---|---|
| Câmera | fixa (não medido) | fixa (desvio ≤ 0,1 px) | fixa (desvio < 0,2 px) |
| Erro da calibração (cliques) | 0,13 m, 89 marcações | 0,10 m, 55 marcações | 0,13 m, 79 marcações |
| Erro em cliques de conferência (mediana) | 7,7 cm | 5,4 cm | 7,4 cm |
| Acerto de time | 81,8% | 80,1% | 80,0% com `--color-groups 3` (48,4% sem) |
| Recall de pessoa em quadra | 94,8% | 95,4% | 93,2% |
| Recall de árbitro | 3,2% | 85,0% | 30,2% |
| IDs criados (vídeo limpo inteiro) | 209 em 7 min 21 s | 235 em 8 min 58 s | 379 em 7 min 50 s |
| IDs com 3 s ou mais em quadra | 180 | 216 | 311 |
| Trilha mais longa de um jogador | 91 s | 85 s | 63 s |
| Arremessos detectados | 47 | 133 | 36 |

Estes números já incluem a correção dos ids de classe do detector (ver
"Correção de classes", abaixo). Antes dela, os IDs eram quase o dobro (427,
416 e 532), porque cada número de camisa virava um "jogador" rastreado.

A contagem de IDs é da mesma ordem na LPB e no Paulista, mas a maior parte
dela vem dos cortes, não do rastreador. O vídeo limpo é a junção de 25
pedaços na Etapa 2 (mediana de 18 s) e 33 na Final (mediana de 6 s), e a cada
emenda as pessoas reaparecem em outro lugar e ganham ID novo. Com 7 a 8
pessoas em quadra (6 jogadores e 1 ou 2 árbitros), um rastreio perfeito
dentro de cada pedaço já daria de 175 a 200 IDs na Etapa 2 e de 231 a 264 na
Final. O medido, 216 e 311, fica de 10% a 35% acima disso.

Ou seja, dentro de um trecho contínuo o rastreador perde relativamente pouco.
O que impede estatísticas por jogador é outra coisa: nada liga a mesma pessoa
de um pedaço ao seguinte. E a contagem de IDs não mostra trocas de identidade
entre duas pessoas, que não foram medidas. A trilha mais longa da Etapa 2
(85 s) é maior que o maior pedaço contínuo (62 s), sinal de que um ID
atravessou uma emenda e pode ter passado de uma pessoa para outra.

A contagem de arremessos também não é plausível: 133 em 9 minutos na Etapa 2,
numa partida que terminou 18 x 6.

## Métricas contra anotação manual

60 ou 61 frames por partida, espaçados pelo vídeo limpo, anotados no CVAT por
correção das caixas previstas (`scripts/export_cvat_preannotations.py`) e
avaliados com `scripts/evaluate_against_cvat.py` (IoU 0,5). As anotações estão em
[`anotacoes/`](anotacoes/README.md).

| | LPB Jogo8 | Paulista Etapa 2 | Paulista Etapa Final |
|---|---|---|---|
| Jogadores / árbitros anotados | 359 / 62 | 350 / 60 | 358 / 116 |
| Recall de jogador | 94,4% | 94,9% | 96,1% |
| Precisão de jogador | 76,9% | 88,3% | 79,1% |
| AP de jogador | 0,85 | 0,94 | 0,89 |
| Recall / precisão de árbitro | 3,2% / 33,3% | 85,0% / 87,9% | 30,2% / 97,2% |
| mAP (jogador + árbitro) | 0,43 | 0,87 | 0,59 |
| Recall / precisão de pessoa em quadra | 94,8% / 89,3% | 95,4% / 90,1% | 93,2% / 93,8% |
| Acerto de time | 81,8% | 80,1% | 80,0% com `--color-groups 3` (48,4% sem) |

**O pipeline não vai pior fora da LPB.** O recall de pessoa em quadra fica
entre 93% e 95% nas três partidas, e o acerto de time em torno de 80% nas
três. O que varia é a arbitragem: o detector reconhece 85% dos árbitros na
Etapa 2, 30% na Final e só 2 de 62 na própria LPB, onde o árbitro veste cinza
e é quase sempre lido como jogador. É isso que puxa o mAP para baixo, não a
detecção de jogadores.

Na LPB, os 82 "jogadores" a mais que o pipeline prevê são 58 árbitros lidos
como jogador, 9 duplicatas e 39 caixas onde não há ninguém em jogo: reservas
em pé junto à mesa ou à lateral, que o filtro de quadra não separa.

Na Final, o detector encontra as pessoas tão bem quanto na Etapa 2 (93% de
recall de pessoa), mas reconhece como árbitro só 35 dos 116 anotados: os
outros entram como jogador, o que derruba a precisão de jogador e o mAP. Sem
`--color-groups 3`, o acerto de time é 48,4%, o mesmo que sortear.

Com `--color-groups 3`, quem fica sem time é quase sempre árbitro. Contando
"jogador sem time" como árbitro, a Final vai a 93,0% de recall e 94,6% de
precisão de jogador, 77,6% / 75,6% de árbitro e mAP 0,79.

Critérios da anotação: entra quem está em jogo com os pés dentro das linhas
(jogadores e arbitragem); reserva em pé na beira da quadra, banco e torcida
não entram; pessoa parcialmente tapada é anotada na parte visível quando
aparece um quarto do corpo ou mais; em frames de substituição, quem entra e
quem sai são anotados, mesmo passando de 3 por time.

Limites: são cerca de 60 frames de um jogo por cenário, então diferenças de 1
ou 2 pontos entre as partidas não devem ser lidas como reais; a anotação parte
das caixas do próprio pipeline, o que tende a favorecê-lo; e as previsões
avaliadas vêm depois do corte de confiança (0,5) e do filtro de quadra, então
o AP é calculado sobre uma curva truncada.

### Limite de 3 por time e 2 árbitros (`--roster-limit`)

Regra por frame pedida pelo grupo: quem excede o limite troca de time se o
outro tiver vaga; senão, é removido.

| | Etapa 2 sem | Etapa 2 com | Final sem | Final com |
|---|---|---|---|---|
| Acerto de time | 80,1% | 81,5% | 80,0% | 81,1% |
| Recall de jogador | 94,9% | 89,7% | 96,1% | 94,1% |
| Precisão de jogador | 88,3% | 90,2% | 79,1% | 80,4% |
| Recall de pessoa em quadra | 95,4% | 90,7% | 93,2% | 90,5% |
| Recall de árbitro | 85,0% | 81,7% | 30,2% | 16,4% |

A regra rende cerca de 1 ponto de acerto de time e custa de 2 a 5 pontos de
recall: ela remove gente que estava em quadra. Como o erro de time não vem de
excesso de pessoas num time, limitar a contagem não o corrige. Do jeito que
está, não compensa ligar por padrão. Na Final as duas colunas usam
`--color-groups 3`.

### Correção de classes

A primeira medida da Etapa 2 deu precisão de 72,0% para jogador: 461 caixas
previstas para 350 reais, a maioria caixas pequenas sobre o número da camisa.
A causa é um erro de numeração de classes já corrigido por João Vitor Sampaio
na branch `feature/deteccao-arremesso-pedroejoao` (commit `4169873`): o
checkpoint numera as classes a partir de 1 e `classes.py` a partir de 0, então
`number` era lido como `player`. Com a correção trazida para esta branch, a
precisão foi a 88,3% com o mesmo recall, e os IDs caíram quase pela metade.

Não mudaram com a correção: o acerto de time (80,1% antes e depois), os IDs
com 3 s ou mais (250 -> 216 na Etapa 2) e os arremessos (137 -> 133).

## Partidas

| | Etapa 2, Série Ouro, Dia 3 | Etapa Final |
|---|---|---|
| Vídeo | `youtube.com/watch?v=DtmIwcdTpE8` (5 h 06) | `youtube.com/watch?v=cG5WHYpMG6g` (6 h 46) |
| Partida | Drible Certo/IFC (preto) × Unimed Cohab (branco) | Branco × Azul |
| Intervalo no vídeo original | 01:20:05 – 01:36:50 | 00:25:30 – 00:47:42 |
| Duração bruta | 16 min 45 s | 22 min 12 s |
| Trechos removidos | 26 | 65 (32 fora do plano aberto) |
| Duração limpa | 8 min 58 s (54%) | 7 min 50 s (35%) |
| Resolução | 1280x720, 30 fps | 1280x720, 30 fps |

A Etapa Final tem pouco plano aberto: só 35% da partida sobra depois de tirar
replays, close-ups, câmera secundária e tempo sem bola em jogo.

Os cortes vêm das planilhas `Corte_videos/templates/partidas_outras_ligas.csv`
e `cortes_internos_outras_ligas.csv`. Depois da limpeza, o
`Corte_videos/detectar_plano_aberto.py` não encontrou nenhum trecho fora do
plano aberto em nenhum dos dois vídeos.

## Homografia

Calibração manual única por vídeo, com o template da quadra oficial 3x3
(`assets/court_3x3_fiba.json`, 15 x 11 m).

| Etapa 2 | Etapa Final |
|---|---|
| ![Calibração da Etapa 2](calibracao_etapa2.jpg) | ![Calibração da Etapa Final](calibracao_final.jpg) |

O que fez diferença:

- **Linhas e arcos em vez de só pontos.** Com 8 pontos a Etapa 2 dava 0,25 m.
  Marcando o arco de 2 pontos e as bordas do garrafão ao longo da pintura,
  caiu para 0,10 m.
- **Pontos sem marco visual atrapalham.** O ponto "reta vira arco" foi
  apontado como suspeito pelo calibrador e removido. O arco clicado cobre a
  mesma região com mais precisão.
- **Cantos fora do quadro não são problema.** Nos dois vídeos a lateral perto
  da câmera não aparece, e a calibração fechou sem ela.

O Jogo8 da LPB foi recalibrado pela mesma pessoa e com o mesmo método, para a
comparação ser justa: 0,13 m com 89 marcações
(`assets/calibration/Jogo8_IFPB_vs_BSL_dupla3.json`). A calibração que já
existia para esse jogo (`Jogo8_IFPB_vs_BSL.json`, 7 pontos, 0,18 m) não foi
alterada. Na LPB, a lateral oposta à câmera foi apontada como suspeita pelo
calibrador (mais de 0,5 m de desvio) e ficou praticamente fora do ajuste.

### Conferência em cliques independentes

O erro da tabela acima é o dos próprios cliques usados no ajuste. Para medir a
calibração fora dele, cada quadra recebeu uma segunda rodada de cliques, só em
linhas e arcos e em outros pontos da pintura, que não entrou em calibração
nenhuma. O `scripts/check_calibration_holdout.py` projeta esses cliques com a
calibração original e mede a distância, em metros, até a linha correspondente.

| | LPB Jogo8 | Paulista Etapa 2 | Paulista Etapa Final |
|---|---|---|---|
| Cliques de conferência | 49 | 33 | 37 |
| Mediana | 7,7 cm | 5,4 cm | 7,4 cm |
| 90% dos cliques abaixo de | 31,6 cm | 8,3 cm | 20,7 cm |
| Pior clique | 79,5 cm | 30,7 cm | 46,3 cm |
| Pior região | lado oposto à câmera (garrafão esq. 42 cm, lateral esq.) | semicírculo sob a cesta (23 cm) | lateral do fundo (35 cm) |

A mediana fica entre 5 e 8 cm nas três quadras. O miolo (garrafão, lance
livre, arco) fica abaixo de 10 cm em todas; o erro cresce no lado mais
distante da câmera, onde cada pixel cobre mais piso. A Etapa 2 é a mais
uniforme e a LPB a menos: a quadra do Paulista não é mais difícil de calibrar
que a da LPB.

Na Etapa 2, o semicírculo sob a cesta errou mais de 20 cm tanto na calibração
quanto na conferência, clicado de forma independente nas duas vezes. O mais
provável é que a pintura não siga a medida do modelo oficial.

A calibração anterior do Jogo8 (`Jogo8_IFPB_vs_BSL.json`, 7 pontos) está
**espelhada**: os lados esquerdo e direito da quadra estão trocados. Projetando
o mesmo pixel com as duas calibrações, as coordenadas ao longo da linha de
fundo somam sempre 15 m, a largura da quadra. Pela convenção do
`court_3x3_half.json` (esquerda de quem olha para a cesta a partir do meio da
quadra), a orientação correta é a da calibração nova. Com pontos em posições
simétricas, o erro de ajuste não acusa a troca; marcar uma linha de um lado só
(uma lateral, um lado do garrafão) acusa. Nos elementos simétricos, em que o
espelhamento não pesa, a calibração anterior tem 27 cm de mediana no arco de 3
pontos, contra 7 cm da nova.

Limites: a medida mistura erro da calibração com erro de clique, são poucas
dezenas de cliques por quadra e as dimensões são as oficiais, não medidas no
piso. Os 2–4 cm reportados para a LPB em `docs/calibracao-homografia-3x3-lpb.md`
(branch `feature/validacao-pipeline/pedro-joao`) vêm de um refinamento
automático sobre milhares de pixels de linha, então são uma medida mais forte
que esta.

## O que funcionou

- Download só do intervalo da partida e limpeza pelas planilhas, sem ajuste
  manual de tempo.
- Câmera fixa nos dois vídeos limpos: uma calibração vale para o vídeo inteiro.
- Calibração com erro na mesma faixa da LPB (0,10 e 0,13 m contra 0,13 m).
- Na Etapa 2, árbitra reconhecida como `referee` em 85% dos casos e times
  separados sem nenhum ajuste (80% de acerto, o mesmo nível da LPB).

![Conferência de times da Etapa 2](teams_check_etapa2.png)

## O que quebrou

**Separação de times na Etapa Final.** O agrupamento por cor separou os
árbitros (camisa verde) de um lado e os dois times misturados do outro:

![Conferência de times da Etapa Final](teams_check_final.png)

Duas causas somadas: o detector rotula os árbitros de verde como `player` na
maior parte dos frames, e o verde é a cor mais distinta da cena, então o
agrupamento em dois grupos isola o verde em vez de separar branco de azul.

**Correção.** O `main_3x3.py` ganhou a opção `--color-groups 3`: as cores são
agrupadas em três, os dois grupos com mais recortes viram os times e o
terceiro fica sem time. Nos mesmos 278 recortes da Final, o resultado passa a
ser 123 brancos, 115 azuis e 40 sem time (a arbitragem):

![Agrupamento da Final em três grupos](teams_check_final_3grupos.png)

Ou seja, o classificador de cor distingue branco de azul sem dificuldade; o
que derrubava a separação era a arbitragem entrar como jogador.

Na Final inteira, com e sem a opção (rodadas anteriores à correção de
classes, com os mesmos 532 IDs nas duas):

| | Branco | Azul | Sem time |
|---|---|---|---|
| Sem a correção (2 grupos) | 94 IDs, 506 m | 438 IDs, 3.973 m | — |
| Com `--color-groups 3` | 241 IDs, 2.141 m | 193 IDs, 1.765 m | 98 IDs, 573 m |

Sem a correção, "Branco" eram os árbitros. Com ela, a distância fica
equilibrada entre os times e a arbitragem sai para o grupo sem time.

A opção é manual: o padrão continua sendo 2 grupos, porque num jogo em que a
arbitragem já é reconhecida (como a Etapa 2) um terceiro grupo dividiria um
dos times. Contra os frames anotados, o acerto de time da Final vai de 48,4%
para 80,0% com a opção.

Outros problemas:

- **Árbitro perto da câmera (Final).** Ocupa parte grande do quadro e, com os
  pés cortados pela borda, é projetado em posição errada no minimapa.
- **Pessoas de fora entrando como jogador.** Gente na beira da quadra passa
  no filtro de área de jogo. Pesa mais na LPB, onde os reservas ficam em pé
  junto à mesa e à lateral.
- **Detecções duplicadas.** O detector às vezes devolve duas ou três caixas
  quase idênticas, de classes diferentes, para a mesma pessoa.
- **Placar da transmissão.** Dígitos do placar apareciam nas amostras de cor
  dos times. Eram detecções da classe `number` lidas como jogador; é o mesmo
  erro de numeração descrito em "Correção de classes".
- **Velocidades máximas de 30–32 km/h.** Aparecem nos três vídeos, inclusive
  na LPB, então vêm do pipeline (provavelmente saltos de posição em troca de
  ID) e não dos vídeos novos. A máxima é 32,4 km/h nas duas partidas do
  Paulista: é exatamente o teto de 9 m/s do `PlayerHeatmapTracker`
  (`max_speed_mps`), que descarta amostras acima disso. A "velocidade máxima"
  reportada é o teto, não uma medida.
- **Garrafão muda de cor na Final** (amarelo ↔ laranja, iluminação do local).
  Não afetou a calibração.

## O que precisa de ajuste

1. Manter a identidade de cada jogador ao longo do jogo: reiniciar o
   rastreador a cada emenda do vídeo limpo e religar as pessoas entre os
   trechos. Hoje isso invalida as estatísticas por jogador.
2. Melhorar a classe `referee` do detector. O `--color-groups 3` contorna o
   problema na separação de times, mas o árbitro continua contando como
   pessoa em quadra e entrando no minimapa.
3. Subir o acerto de time, parado em cerca de 80% nas três partidas.
4. Separar reservas de jogadores em quadra, principalmente na LPB.
5. Rever a regra de detecção de arremesso, que conta muito mais do que houve.
6. Revisar o cálculo de velocidade: a máxima reportada é o teto do cálculo.
7. Corrigir a calibração espelhada `assets/calibration/Jogo8_IFPB_vs_BSL.json`.

## Pendente

- Testar as correções para o acerto de time (peso maior para votos recentes,
  não votar com caixas sobrepostas) contra as anotações já feitas.

O passo a passo para repetir o processo com outra liga está em
[`docs/guia-video-externo.md`](../guia-video-externo.md).
