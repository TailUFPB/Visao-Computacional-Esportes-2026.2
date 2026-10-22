# Task 4 (issue #23) — versão do Chaves

Homografia + identificação de jogadores nas duas partidas do Paulista 3x3 cortadas por
Sarah e Chaves. Branch `feature/integracao-paulista/chaves` = `feature/prep-video/joao-sarah`
(que já contém `feature/pipeline-3x3` do Carlos) + merge de `feature/validacao-pipeline/thiago-marco`.
Spec e plano em [`../planejamento/`](../planejamento/).

**Em resumo (21/10).** Calibração da Sarah (solver do Carlos) com 3–4 px de erro; time por
agrupamento de cor no tronco, com a mesma configuração nos dois jogos (91% na E2, 83% na Final);
identidade com **79% de acerto em três testes cegos (144 de 182 referências)**, contra 58% do
tracking original, e trocas de 31 para 17; zero piscada curta e 80% dos frames com os 6 IDs; vídeo
no estilo de transmissão. Detalhes nas seções 7 a 9.

## Dados

| Partida | Vídeo limpo | Trechos processados (60 s, 15 fps) |
|---|---|---|
| Etapa 2 — Drible Certo/IFC (branco) × Unimed Cohab (preto) | `Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.mp4` (538 s) | 30 s, 238 s, 447 s |
| Final — Branco × Azul | `Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL.mp4` (470 s) | 30 s, 205 s, 380 s |

Seis trechos de 60 s (início, meio, fim), não as partidas inteiras. A câmera é fixa nos
vídeos limpos, então cada partida tem uma calibração só (clicada sobre a mediana do vídeo
inteiro). O `CameraGuard` do Thiago confirmou a câmera em 898 de 900 frames em cada trecho,
mas compara com a mediana do próprio trecho, não com a imagem da calibração.

## 1. Calibração — erro de reprojeção por partida

Medido nos cliques de conferência (`assets/calibration/conferencia/`), que não entraram em
nenhum ajuste. Metros = distância ao elemento oficial da quadra; px = distância do clique ao
elemento oficial projetado na imagem. `task4/calibration_compare.py` → `calibracao.json`.

| Partida | Método | Mediana | Média | Máx. |
|---|---|---|---|---|
| E2 | **Solver do Carlos** (pontos + linhas + arcos) | **5,4 cm / 3,1 px** | 6,1 cm / 4,0 px | 30,7 cm / 13,6 px |
| E2 | Só pontos (núcleo do tuner do Marco) | 9,1 cm / 7,5 px | 11,3 cm / 7,9 px | 36,6 cm / 32,7 px |
| E2 | Carlos + refinamento por linhas (Thiago) | 6,1 cm / 3,4 px | 10,1 cm / 4,4 px | 43,8 cm / 14,7 px |
| E2 | Automático pelo garrafão (Thiago) | falha: garrafão cortado pela borda | | |
| Final | **Solver do Carlos** | **7,4 cm / 3,6 px** | 10,8 cm / 5,0 px | 46,3 cm / 34,3 px |
| Final | Só pontos | 7,3 cm / 4,0 px | 13,3 cm / 7,0 px | 63,0 cm / 54,6 px |
| Final | Carlos + refinamento por linhas | 6,6 cm / 2,8 px | 10,6 cm / 4,4 px | 57,2 cm / 32,0 px |
| Final | Automático pelo garrafão | falha: orientação do garrafão ambígua | | |

As medianas do solver do Carlos batem com o relatório da Sarah (5,4 e 7,4 cm), o que confere
a métrica. O "só pontos" usa os mesmos cliques de pontos com `cv2.findHomography`; não inclui
o ajuste interativo do tuner do Marco, que precisa de alguém na tela.

## 2. Times — regras de cor por jogo × `TeamClassifierColor`

> **Correção (rodada 2):** a comparação desta seção é injusta com o classificador do Carlos. Ele
> recebeu recortes da caixa inteira, com a quadra azul e o garrafão amarelo no histograma, mas foi
> feito para recortes segmentados (`CourtTeamCalibrator`, como a Sarah usa no `main_3x3.py`). Sem
> fundo, ele acerta 94,3% na E2 e 86,9% na Final, mais que as regras de cor. Ver a seção 7.

Contra os rótulos CVAT de Sarah e Chaves (≈60 frames por partida; `task4/team_compare.py` →
`times.json`). O classificador do Carlos foi ajustado sem rótulos com recortes dos trechos.

| Partida | Regras (primeiro que passa) | Regras (maior margem) | Carlos, 2 grupos | Carlos, 3 grupos |
|---|---|---|---|---|
| E2 — acerto de time | 90,9 % | **92,0 %** | 77,1 % | 49,7 % |
| E2 — recall de árbitro | 100 % | 100 % | 0 % | 0 % |
| Final — acerto de time | 65,1 % | **72,1 %** | 49,4 % | 46,1 % |
| Final — recall de árbitro | 81,0 % | 81,0 % | 0 % | 75,9 % |

Sem time: 4,6 % (E2) e 2,8 % (Final) com as regras. Na Final a camisa branca sai salmão sob
a luz do shopping (hue 5–15, saturação 70–120); a primeira regra ("branco = pouca saturação")
deixava 67 % sem time. As faixas finais vieram de 35 recortes de atletas identificados em
frames fora dos anotados no CVAT. O erro que sobra na Final é o azul listrado lido como branco.
No classificador do Carlos, "sem time" (-1, só com 3 grupos) conta como árbitro, como em
`scripts/evaluate_against_cvat.py`; por isso o "sem time" dele é sempre 0 e o recall de árbitro
com 2 grupos é 0 por construção. A Sarah mediu 80 % na Final com o Carlos e `--color-groups 3`, mas com votos acumulados por
track no `main_3x3.py`; aqui é por detecção, sem votos.

## 3. Identidades — tracking v2 do Thiago no teste cego

Referências: 5 frames numa janela de ~14 s por trecho (protocolo dos 15 s do Thiago), formato
`frame / detection_index / person`, anotadas só sobre recortes de detecções **antes** de rodar
o tracking nos trechos (commit `6fa7434`). Só entraram pessoas identificáveis por número,
cabelo ou eliminação; 113 referências no total. **Anotação única, sem segunda
conferência.**

- **Antes:** configuração escolhida pelo Thiago (`continuity_f0.2_c1`), com o mínimo para rodar no jogo: cores e quota 3/3 da config.
- **Depois:** escolha de time pela maior margem (`team_selection: best`), decidida e congelada (`task4/after_tracking.json`) só no trecho de desenvolvimento (E2 238 s).

| Trecho | Papel | Refs | Antes: certos / trocas / "?" | Depois: certos / trocas / "?" |
|---|---|---|---|---|
| E2 238 s | desenvolvimento | 24 | 14 / 4 / 5 | 16 / 4 / 3 |
| E2 30 s | cego | 22 | 21 / 1 / 0 | 21 / 1 / 0 |
| E2 447 s | cego | 25 | 21 / 2 / 1 | 21 / 2 / 1 |
| Final 205 s | cego | 16 | 8 / 4 / 4 | 8 / 4 / 4 |
| Final 30 s | cego | 15 | 8 / 3 / 4 | 7 / 6 / 1 |
| Final 380 s | cego | 11 | 7 / 2 / 2 | 7 / 2 / 2 |
| **Cegos** | | **89** | **65 (73 %) / 12 / 11** | **64 (72 %) / 15 / 8** |

"Certos" = referências com o ID certo no melhor pareamento pessoa↔ID (`assess_tracking_v2.assess`);
"trocas" = mudanças de ID da mesma pessoa entre as referências; "?" = pessoa observada sem ID
confirmado. `task4/summarize.py` → `tracking.json`. Vídeos: `outputs/task4/<trecho>/videos/`.

**Ressalva na Final:** as faixas de cor da Final foram medidas em recortes de atletas dos
trechos de 30 s e 205 s, os mesmos frames das referências desses trechos. O antes/depois
continua comparável (as duas variantes usam as mesmas regras), mas o acerto absoluto da Final
nesses dois trechos pode estar otimista; o trecho de 380 s não participou do ajuste de cor.

**O ajuste não generalizou.** Melhorou o trecho de desenvolvimento (14 → 16), empatou na E2
cega e piorou um trecho da Final (3 → 6 trocas). Fica como opção na config, desligada por padrão.
A busca de parâmetros do tracker (`task4/tune_dev.py`) mostrou pouca sensibilidade a
`descriptor_gate` e ao peso de aparência; quota 4/4 trocou acertos por trocas.

## 4. Código do Carlos (`feature/pipeline-3x3`) — o que entra

| Item | Decisão | Por quê |
|---|---|---|
| `court_calibration.py` + `half_court.py` (solver pontos/linhas/arcos, erro em m) | **Adota** | Menor erro de conferência nas duas partidas; virou a calibração do tracking (`run_game.py calibrate`) e a base da métrica de erro em m/px. |
| `scripts/calibrate_3x3_court.py` | **Adota** (já usado) | As calibrações das duas partidas vieram dele; o automático do Thiago falha nos dois vídeos. |
| `assets/court_3x3_fiba.json` | **Adota** | Mesmo sistema de coordenadas do Thiago (x 0–15, y 0–11, cesta em 7,5; 1,575); um modelo de quadra só. |
| `static_homography_step.py` | **Não adota** | O pipeline do Thiago não é por steps; a homografia fixa entra como `config/refined.json`. |
| `court_filter_step.py` | **Adota em parte** | Mesmo teste (centro da base da caixa contra o retângulo com margem): 0 discordâncias em 42.286 pessoas (`filtro_quadra.json`). Ficou a ideia — limites vindos da config/modelo de quadra — sem a classe. |
| `team_classifier_color.py` + `court_team_calibrator.py` | ~~Não adota~~ **Adota (rodada 2)** | A decisão abaixo veio da comparação injusta (recortes com fundo); ver a seção 7. Texto original: | Por detecção, perdeu para as regras por jogo nas duas partidas (77 × 92 % na E2; 49 × 72 % na Final) e não separa árbitro com 2 grupos. A ideia de cor por jogo em config foi adotada. |
| `main_3x3.py` + `stats_step.py` | **Não adota agora** | Integrar o tracking v2 nele é feature nova; fora do escopo desta task. |

## 5. Melhorias de código

- `run_game.py`: pipeline do Paulista por CLI em qualquer corte (`--video`, `--calibration`, `--config`, `--out`, `--variant`, `--team-selection`); `paulista_pipeline.py` também aceita `--video` / `--out`.
- `weights.py`: caminhos de detector, pose e Re-ID num lugar só (layout do Drive ou `models/<tipo>/`, override por variável de ambiente).
- `game_config.py` + `configs/*.json`: cores de time, arbitragem, quota e limites de quadra por jogo. Sem config, o comportamento original (rosa/preto/verde, quota 3/4) é mantido — `configs/paulista_thiago.json` documenta isso.
- Testes: os 21 originais (`test_tracking_v2.py`, `test_improvement.py`, `tests/test_evaluate_homography.py`) + 9 em `task4/test_task4.py` passam.
- Nada saiu de `experiments/` para `src/`: o tracking v2 ainda depende do formato de caches do experimento.

## 6. O que generalizou, o que quebrou, o que precisa de ajuste

**Generalizou:** calibração do Carlos (3–4 px de mediana nas duas partidas); tracking v2 na E2
(42/47 referências cegas, 3 trocas); filtro de quadra; arbitragem de verde fora do tracking na E2.

**Quebrou:**
- Calibração automática do Thiago: depende de garrafão amarelo inteiro e cesta à direita; falha nos dois vídeos.
- Final: 23/42 referências cegas (55 %). Camisa azul listrada lida como branca, árbitro de verde andando dentro da quadra, sobreposição perto do garrafão.
- Regras de cor fixas por jogo: a primeira regra da Final deixava 67 % sem time; cada jogo precisa de calibração de cor.

**Precisa de ajuste:**
1. Classificação de time na Final (72 %): votos por track, como no `main_3x3.py`, ou classificador treinado.
2. Quota por time é limite de vida inteira: impede IDs novos, mas também impede substituições.
3. Frente e costas da mesma atleta (logos vermelhos na frente, número verde atrás na E2) confundem a aparência.
4. Teste cego pequeno (113 referências, 6 trechos de 60 s) e anotado por uma pessoa só.

## 7. Rodada 2 (20/10) — time sem fundo, emendas e Re-ID maior

Spec em `../planejamento/specs/2026-10-20-task4-rodada2-design.md`. Ponto de partida: a comparação
com a versão da Sarah (`main_3x3.py`, commit `7c72e3a`), que mostrou o time dela melhor que o meu e
a seção 2 injusta com o classificador do Carlos. No tracker do Thiago o time é uma trava dura
(track e detecção de times diferentes não se ligam), então erro de time vira erro de identidade.

**Protocolo.** Desenvolvimento = os 6 trechos da rodada 1. Teste = 4 trechos novos (E2 130 s e
340 s; Final 115 s e 290 s), anotados às cegas e gravados no commit `6ff2195` antes de qualquer
tracking neles; só entra quem aparece em 2 ou mais frames (58 referências). A combinação foi
escolhida no desenvolvimento e congelada no commit `8402252` (`task4/r2_frozen.json`) antes de
rodar no teste.

### Time (rótulos CVAT, por detecção) — `task4/team_compare2.py` → `times_r2.json`

| Método | E2 | Árbitro E2 | Final | Árbitro Final |
|---|---|---|---|---|
| Regras de cor (rodada 1, maior margem) | 92,0% | 100% | 72,1% | 81% |
| Carlos com fundo (comparação injusta da rodada 1) | 74,6% | 0% | 49,4% | 0% |
| Carlos + segmentação, 2 grupos (como a Sarah na E2) | 94,3% | 0% | 49,4% | 0% |
| Carlos + segmentação, 3 grupos (como a Sarah na Final) | 74,3% | 0% | 86,9% | 81% |
| **Híbrido + segmentação** (árbitro pela regra, 2 grupos entre os demais) | **94,0%** | **100%** | **86,9%** | **81%** |
| **Híbrido + tronco pela pose** (sem modelo de segmentação) | 91,4% | 100% | 83,0% | 81% |

O híbrido usa a mesma configuração nos dois jogos; na versão da Sarah é preciso escolher 2 ou 3
grupos por jogo.

### Identidade — `task4/r2_summary.py` → `tracking_r2.json`

| Variante | Desenvolvimento (113) certos / trocas / ? | **Teste cego (58)** certos / trocas / ? |
|---|---|---|
| Rodada 1, regras (antes) | 79 / 16 / 16 | 30 / 12 / 13 |
| Rodada 1, maior margem (depois) | 80 / 19 / 11 | 34 / 9 / 10 |
| Híbrido pela pose, só ele | 80 / 21 / 12 | 36 / 12 / 7 |
| **Rodada 2 congelada** | **99 / 11 / 5** | **43 / 7 / 6** |

Teste por partida: E2 19 → 23 de 35; **Final 11 → 20 de 23** (1 troca).

A rodada 2 congelada = híbrido pela pose + time com confiança abaixo de 0,05 vira `unknown` (não
trava a associação) + pausa nas emendas do vídeo limpo (sem velocidade e com o gate de posição
aberto; a pessoa é religada pela aparência) + Re-ID OSNet x1_0. Parâmetros do Thiago no resto.

### O que foi testado e não entrou (desenvolvimento)

| Ideia | Resultado |
|---|---|
| Segmentação no lugar da pose | 83/113: melhor no CVAT, pior no tracking; e exige um modelo a mais |
| Time como custo em vez de trava, com voto por track | 30+ trocas: a trava dura protege a identidade |
| Quota só sobre tracks ativos | sem efeito em 60 s |
| Limiar de confiança 0,10 | pior que 0,05 |

### Ressalvas

- Teste pequeno (58 referências, 4 trechos) e anotação de uma pessoa só.
- O trecho E2 340 s tem substituições e muita sobreposição: ficaram só 10 referências.
- As emendas vêm de `Corte_videos/emendas` da branch da Sarah (cópia em `task4/emendas/`).

## 8. Rodada 3 (20/10) — segundo teste cego, destroca e leitura de número

**Segundo teste cego.** O teste da rodada 2 tinha só 58 referências, então a combinação congelada
(sem nenhuma mudança) rodou em mais 4 trechos inéditos: E2 180 s e 290 s; Final 160 s e 340 s.
As 69 referências desses trechos foram anotadas às cegas e gravadas no commit `c9eab94` antes de
qualquer tracking neles. O trecho Final 160 s tem uma substituição, com 8 pessoas diferentes.

| Variante | Teste r3 (69) certos / trocas / ? | E2 (34) | Final (35) |
|---|---|---|---|
| Rodada 1, regras (antes) | 41 (59%) / 11 / 11 | 24 | 17 |
| Rodada 1, maior margem (depois) | 45 / 8 / 10 | 23 | 22 |
| Híbrido pela pose, só ele | 48 / 8 / 8 | 27 | 21 |
| **Rodada 2 congelada** | **57 (83%) / 5 / 4** | **31** | **26** |

A congelada ganha nos 4 trechos (10/13, 21/21, 15/20, 11/15). Somando os dois testes cegos:
**100 de 127 (79%)** contra 71 (56%) do tracking do Thiago com as regras de cor, e trocas de 23 para 12.

**Destroca depois de sobreposição (testada e descartada).** `RecoveryTracker.check_swaps`: quando
duas pessoas do mesmo time se sobrepõem e depois se separam, compara pela galeria de Re-ID se a
troca dos IDs explica melhor a aparência; se sim, destroca. Nos 10 trechos com a rodada 2
(171 referências): 142 certos sem destroca; 140 com margem 0,05; 142 com margem 0,15. Sem ganho:
as trocas que sobram são entre companheiras de time com uniforme igual, e o OSNet não separa as
duas com segurança no instante da separação. O código fica, desligado por padrão (`swap_check`).

**Leitura do número da camisa (spike, sem código).** O detector já acha a classe `number` com
confiança ≥ 0,6 em boa parte das jogadoras, mas os recortes têm 15–35 px. O EasyOCR pronto leu 3 de
8 números conferidos à mão. Não serve como está: precisaria de um modelo treinado em números de
camisa (ou de recortes maiores), o que fica como próximo passo.

**Segundo anotador.** As referências continuam com uma pessoa anotando só. O pacote para uma segunda
anotação independente está em `anotacao-segundo-anotador.md`, com a comparação em
`task4/compare_annotators.py` (concordância por pares "mesma pessoa?" e Jaccard).

## 9. Rodada 4 (21/10) — sem piscada e vídeo no estilo de transmissão

Spec em `../planejamento/specs/2026-10-20-task4-rodada4-design.md`. O objetivo era o vídeo da
apresentação parecer um produto profissional: ID que não some nem troca, mapa limpo e visual de
transmissão.

**Diagnóstico.** Na rodada 2 congelada, cada trecho de 60 s tinha cerca de 200 piscadas (um ID que
some e volta em até 1 s), e só 15–46% dos frames mostravam os 6 IDs. Nos frames em que o ID sumia,
em 45% a detecção estava lá e o tracker não a ligava (aparecia `?`); em 24% a jogadora estava coberta
por outra; em 16% a detecção tinha confiança baixa; e só em 13% o detector não achou nada.

**Segunda passada (`offline_refine.py`).** Roda depois do tracking, sobre o trecho inteiro (o vídeo
é gravado, então dá para olhar antes e depois):

- lacunas de até 1 s de um ID recebem a detecção que já estava no frame (`?` ou de confiança baixa,
  do mesmo time, mais sobreposta à caixa interpolada) ou, sem detecção, a posição interpolada,
  marcada `interpolated` (não conta como observação e aparece tracejada no vídeo);
- lacunas de até 3 s recebem só detecções perto da posição esperada na quadra, e depois a passada
  curta de novo;
- nada atravessa frame sem câmera confirmada.

Escolhida nos 6 trechos de desenvolvimento e congelada no commit `e13ebcc`
(`task4/r4_frozen.json`) antes de rodar em qualquer teste.

| Grupo | Certos (rodada 2 → 4) | Trocas | Piscadas por trecho | Frames com os 6 IDs |
|---|---|---|---|---|
| Desenvolvimento (113) | 99 → 99 | 11 → 11 | 212 → 0 | 28% → 80% |
| Teste 1 (58) | 43 → **45** | 7 → 7 | 218 → 0 | 29% → 81% |
| Teste 2 (69) | 57 → 57 | 5 → 5 | 212 → 0 | 29% → 78% |
| **Teste 3, novo e cego (55)** | 42 → 42 | 5 → 5 | 217 → 0 | 27% → 80% |

O teste 3 tem 4 trechos novos (E2 80 s e 395 s, Final 60 s e 250 s), anotados sobre os recortes e
gravados no commit `874ff9c` antes de qualquer tracking neles. Nele, o tracking original do Thiago
acerta 35 de 55 (64%), e a rodada 2 congelada com a segunda passada acerta 42 (76%).

**Somando os três testes cegos (182 referências):** tracking original 106 certos (58%) e 31 trocas;
rodada 4, **144 certos (79%) e 17 trocas**, com zero piscada curta e 80% dos frames com os 6 IDs.

O preenchimento não piora nenhuma referência e transforma `?` em ID certo onde a jogadora estava
numa lacuna.

**Religação nos cruzamentos e Re-ID ajustado (testados, fora da combinação).** Quase todas as trocas
que sobram vêm logo depois de duas companheiras se cruzarem. A religação compara a aparência média
de antes e de depois do cruzamento e permuta os IDs se ela pedir. Com o OSNet genérico, ganha no
máximo 2 referências e piora com qualquer limiar mais solto. Uma camada ajustada a cada partida
(`task4/reid_head.py`), com rótulos automáticos e treinada só com tempo de jogo fora dos testes,
separa melhor duas companheiras nas referências (AUC de 0,70 para 0,78 recorte a recorte). Mas a
religação com ela fica em 89–93 certos de 113, contra 99 sem religar. O sinal é promissor, só que não
basta: o próximo passo para as trocas é ler o número da camisa ou treinar o Re-ID com mais dados.

**Vídeo (`task4/render_broadcast.py`).** Elipse em perspectiva no pé de cada jogadora, calculada pela
homografia, e etiqueta com o ID na cor do time. As linhas da quadra aparecem discretas. Uma barra
lateral mostra o mapa da quadra (posição suavizada só na exibição, rastro curto) e as jogadoras em
quadra. A posição estimada aparece tracejada; detecção sem identidade, só como contorno cinza. Com
`--before`, gera o lado a lado com a rodada 1.

## Reproduzir

Rodada 2: `task4/make_holdout.sh` (trechos de teste), `task4/r2_run.sh` e `task4/r2_track.sh`
(variantes), `task4/r2_summary.py` (tabelas); a combinação final é
`run_game.py --team-model pose --team-min-confidence 0.05 --params task4/r2_frozen.json`, depois da
etapa `teams`. Rodada 3: `task4/make_holdout.sh <partida>:180 ...` com os trechos da seção 8,
`task4/run_tracking_r1_on.sh`, `task4/r2_run.sh pose base` e `task4/r2_track.sh pose frozen`. Rodada 4:
`task4/r4_eval.py <grupo> --params task4/r4_frozen.json --write r4` (mede e grava
`tracking_v2_r2pose/r4.jsonl`), depois `task4/render_broadcast.py <trecho> <config> <r4.jsonl> <saída.mp4>
[--before tracking_v2/before.jsonl]`. Pesos a mais: `models/reid/osnet_x1_0_msmt17.pth` (HuggingFace `kaiyangzhou/osnet`).

```bash
bash experiments/homography_improvement/task4/make_segments.sh      # cortes
bash experiments/homography_improvement/task4/run_inference.sh      # detecção, pose, Re-ID, calibração
bash experiments/homography_improvement/task4/run_tracking.sh       # antes/depois + avaliação
.venv/bin/python experiments/homography_improvement/task4/calibration_compare.py
.venv/bin/python experiments/homography_improvement/task4/team_compare.py
.venv/bin/python experiments/homography_improvement/task4/court_filter_compare.py
.venv/bin/python experiments/homography_improvement/task4/summarize.py
```

Pesos esperados: `models/detector/rfdetr-m-basketball.pth` (ou layout do Drive),
`models/pose/yolo11n-pose.pt`, `models/reid/osnet_x0_25_msmt17.pth` (HuggingFace `kaiyangzhou/osnet`).
