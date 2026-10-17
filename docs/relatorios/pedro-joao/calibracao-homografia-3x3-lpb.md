# Calibração de homografia 3x3 — vídeos da LPB (ginásio, câmera fixa)

**Data:** 21/09/2026 (Jogos 11–16) e 23/09/2026 (Jogos 1–4)
**Branch:** `feature/validacao-pipeline/pedro-joao`
**Vídeos:** Jogos 11 a 16 da LPB (`CourtSlicer/videos_saida/JogoNN_*/trecho_XX.mp4`) e
Jogos 1 a 4 (`videos/JogoN_*.mp4`), todos 640x360, 30 fps, transmissão por celular

Este documento cobre **só o cenário da LPB**. O cenário outdoor está em
`calibracao-homografia-3x3-drive.md`; a última seção compara os dois. Template,
sistema de coordenadas, `dst_homo_3x3.json` e scripts são os do cenário outdoor
— nada foi regerado.

São **duas rodadas independentes**, no mesmo ginásio e com a mesma câmera, feitas
por pessoas diferentes e com métodos diferentes: os Jogos 11–16 foram calibrados
por refino nas linhas pintadas (seções seguintes) e os Jogos 1–4 só por cliques
(seção "Jogos 1 a 4"). As duas concordam dentro de 18 cm, o que serve de
validação cruzada — a comparação está no fim da seção dos Jogos 1–4.

## Objetivo

Obter uma homografia fixa frame → template FIBA 3x3 para cada jogo da LPB e
verificar se uma única H serve para os seis jogos (a câmera não se move entre
eles: deslocamento dos cantos < 2 px, ORB + RANSAC, medido antes).

## Resultado

Uma H por jogo, todas derivadas da mesma calibração do Jogo11. **A H do Jogo11
serve para os seis jogos**: a diferença entre ela e a H própria de cada jogo é
de 3–5 cm (mediana) e no máximo 23 cm, numa grade de 1 m da quadra.

Erro medido nas **linhas pintadas inteiras**, não nos cliques:

| linha | Jogo11 | Jogo12 | Jogo13 | Jogo14 | Jogo15 | Jogo16 |
|---|---|---|---|---|---|---|
| raio do arco de 3, esq / centro / dir (FIBA 6,75 m) | 6,77 / 6,72 / 6,80 | 6,74 / 6,75 / 6,78 | 6,70 / 6,71 / 6,79 | 6,73 / 6,75 / 6,80 | 6,82 / 6,79 / 6,78 | 6,76 / 6,73 / 6,76 |
| linha de fundo (mediana) | 1,9 cm | 2,0 | 2,0 | 2,0 | 2,0 | 1,9 |
| garrafão (mediana / p90) | 3,9 / 8,3 cm | 3,8 / 8,4 | 3,6 / 8,2 | 3,1 / 7,3 | 4,0 / 8,4 | 3,5 / 8,3 |
| lance livre (mediana) | 2,8 cm | 2,6 | 2,7 | 2,6 | 2,7 | 2,7 |
| lateral oposta à câmera (mediana) | 4,0 cm | 5,0 | 5,0 | 5,0 | 4,5 | 4,0 |
| determinante da parte afim | +10,9 | +10,5 | +12,3 | +10,4 | +9,4 | +9,9 |
| diferença para a H do Jogo11 (mediana / máx) | — | 4 / 10 cm | 4 / 23 | 5 / 14 | 4 / 20 | 3 / 12 |

Sem flip em nenhum jogo. A lateral oposta à câmera é a que mais degrada com a
distância: 7 cm perto da cesta, 15 cm a 11 m do fundo.

Os 8 pontos clicados no Jogo11 ficam a 7–23 cm da H final (holdout 7–20 cm).
Esse é o erro do **clique** a 640x360 — 1 px vale 10 a 30 cm dependendo da
região — e não da H, que é ancorada em ~3.100 pixels de linha.

**Cobertura: 88 % da quadra 15x11 está dentro do frame.** A lateral do lado da
câmera fica fora do enquadramento; jogador rente a ela não aparece em frame
nenhum. É limitação da câmera, não da calibração.

### Teste em frames crus, sem reajuste

Os números acima vêm de frames de mediana. Para saber se a H vale ao longo
do jogo, a H do Jogo11 foi aplicada **sem reajuste** a 696 frames crus dos
seis jogos (1 frame a cada 10 s, 255 trechos), medindo por frame:

| medida | resultado (min–máx em todos os frames) |
|---|---|
| raio do arco de 3 (FIBA 6,75) | 6,77–6,80 m |
| linha de fundo | −3 a +2 cm |
| lateral oposta à câmera | −8 a −16 cm (viés fixo de ≈ −11 cm) |
| semicírculo de não-carga (r = 1,25; **não usado no ajuste**) | 1,02–1,36 m, mediana 1,07 |
| frames com arco fora de 6,75 ± 0,25 m | 0 de 696 |

Variação frame a frame de 1–3 cm: a câmera é estática nos seis jogos. Os
dois desvios que sobram são sistemáticos, não ruído: a lateral distante
≈ 11 cm "para fora" (quadra ligeiramente mais larga que 15 m, ou
extrapolação) e o semicírculo de não-carga ≈ 18 cm menor que a FIBA,
deslocado para o fundo na vista de cima (pintura fora do padrão ou erro da H
num raio de 1,5 m da cesta — a 640x360 não dá para separar).

### Vídeo longo com detector

`outputs/homografia/validacao_lpb_jogo11_longo.mp4`: 600 frames do
`trecho_61` (jogo corrido), gerado pelo `validate_manual_homography.py`.
Conferido jogador a jogador em dois frames, numerando cada detecção no frame
e no tático: quem está na borda do garrafão cai em x ≈ 4,9 (borda é 5,05),
quem está na lateral da mesa cai em x ≈ 0, quem passa a linha de lance livre
cai em y > 5,8. Banco, mesa e a outra quadra caem a 12–25 m do fundo — fora
dos limites, como devem.

O que **não** está bom nesse vídeo é o detector, não a H: ele pega jogadores
da quadra de trás, gente passando e o banco, e às vezes detecta o mesmo
jogador duas vezes. Nada disso é filtrado hoje; o filtro por limites da
quadra (0–15 × 0–11 m) resolve a maior parte.

## Arquivos

| arquivo | o que é |
|---|---|
| `assets/H_lpb_jogo11.json` … `H_lpb_jogo16.json` | matriz H (frame 640x360 → template 30 px/m, margem 20) + metadados |
| `assets/pontos_3x3_lpb_jogo11.json` | os 8 cliques válidos do Jogo11, com `pontos_target` nas coordenadas canônicas do template |
| `assets/pontos_3x3_lpb_jogo11_sintetico.json` | 10 pontos do template projetados no frame pela H final; serve para o `validate_manual_homography.py` rodar sem mudança |
| `scripts/make_median_frame.py` | mediana temporal dos trechos de um jogo (apaga jogadores, limpa as linhas) |
| `scripts/refine_homography_lines.py` | refino da H pelas linhas pintadas (ICP ponto→curva); `--points` para calibrar, `--init-h` para reaproveitar em outro jogo |
| `videos/JogoNN_mediana.png` | frames de mediana (não versionados) |
| `outputs/homografia/jogoNN_{overlay,topview}.png` | conferência visual (não versionados) |

O sistema de coordenadas é o do `assets/dst_homo_3x3.json`: origem no canto
esquerdo da linha de fundo da cesta em jogo, x ao longo da largura, y do fundo
para dentro, 30 px/m, margem de 20 px. No frame da LPB (cesta à direita),
"esquerda" é a lateral **de cima**, a da mesa.

## Como reproduzir

```powershell
$env:PYTHONPATH = "."

# 1. mediana temporal do jogo (≈250 frames de 12 trechos)
python scripts/make_median_frame.py --clips-dir "<CourtSlicer>\videos_saida\Jogo11_IMPERIAL_vs_MNC" --output videos\Jogo11_mediana.png

# 2. cliques no Jogo11 (prepare_homography_points.py: original = mediana, target = court_3x3_template.png),
#    depois substituir pontos_target pelas coordenadas canônicas do dst_homo_3x3.json → assets/pontos_3x3_lpb_jogo11.json

# 3. refino pelas linhas
python scripts/refine_homography_lines.py --image videos\Jogo11_mediana.png --points assets\pontos_3x3_lpb_jogo11.json --output outputs\homografia\jogo11

# 4. outros jogos, sem clique, partindo da H do Jogo11
python scripts/refine_homography_lines.py --image videos\Jogo12_mediana.png --init-h assets\H_lpb_jogo11.json --compare-h assets\H_lpb_jogo11.json --output outputs\homografia\jogo12

# 5. vídeo de validação com o script do cenário outdoor (jogadores no tático)
python scripts/validate_manual_homography.py --video "<CourtSlicer>\...\Jogo11_IMPERIAL_vs_MNC\trecho_02.mp4" --points assets\pontos_3x3_lpb_jogo11_sintetico.json --court assets\court_3x3_template.png --weights models\detector\rfdetr-m-basketball.pth --max-frames 60 --output outputs\homografia\validacao_lpb_jogo11.mp4
```

Pontos clicados no Jogo11 (todos no chão): 2 cantos do garrafão no fundo, 2
pontas e centro da linha de lance livre, topo do arco de 3, interseção da
reta da linha de 3 com o fundo e junção reta/arco — todos do lado oposto à
câmera, o único onde há interseção de linhas visível.

## Problemas encontrados

**1. Sete cliques não seguram a extrapolação.** Só com os pontos (todos
amontoados no garrafão), o holdout dava 5–40 cm e o erro a 15 m do fundo
passava de 1 m. Foi o motivo de trocar "mais cliques" por "linhas inteiras":
o arco de 3 cobre justamente a área de jogo, e a lateral e o fundo fecham o
resto.

**2. A linha de 3 é a tracejada.** O piso tem três marcações sobrepostas
(basquete, futsal, handebol). O arco branco sólido perto da câmera parece a
linha de 3 mas não é — os pixels da linha **tracejada** caem a 6,72–6,80 m
da cesta (histograma de raios), exatamente a FIBA. O sólido é de outro esporte.

**3. Não existem linha central nem círculo central de basquete.** O círculo
no piso azul tem ~3 m de raio (futsal), e a "linha central" passa a ~10,6 m do
fundo (futsal). Os pontos `far_*` do template (11 m) não existem pintados, e a
ideia de usar linha central e círculo central da 5x5 como pontos extras foi
abandonada — o basquete da LPB não tem marcação além do arco de 3.

**4. Cliques ambíguos são piores que nenhum clique.** Dois cliques da primeira
rodada foram em "onde a imagem termina" e "limite da quadra", que não são
coordenadas conhecidas; um terceiro trocou o topo do arco pelo semicírculo de
lance livre no template. Regra adotada: só interseção de linha pintada.

**5. Quadra cortada pelo enquadramento (12 %).** A lateral do lado da câmera e
o canto próximo do fundo caem fora do frame; a interseção da linha de 3 com o
fundo desse lado fica sob o placar.

**6. `cv2.imread`/`imwrite` com acento no caminho.** As pastas dos jogos têm
"MANÍACOS" e "FÚRIA". Os scripts novos leem e gravam via `np.fromfile` +
`imdecode`/`imencode`, como já feito no cenário outdoor.

**7. Ambiente.** Este repositório não tem `.venv`; os scripts rodaram com o
Python do `CV_2026.1-main/.venv` (3.12, cv2, torch, rfdetr, trackers), que já
tinha tudo. O `uv.lock` versionado ainda não tem `trackers`.

## Limitações

- **Erro de ~5–15 cm, crescendo longe da cesta.** Não dá para fazer muito
  melhor a 640x360 com celular; se a transmissão original existir em resolução
  maior, marcar nela (a H escala por um fator constante).
- **Lente.** Não há evidência forte de distorção (fundo e lateral ficam retos
  na vista de cima), mas os 15 cm na lateral distante podem ter um componente
  de lente. Não foi corrigido.
- **Ainda não entra no pipeline.** Mesmo problema do cenário outdoor: o
  `HomographyStep` só monta H a partir de keypoints por `class_id`. Para usar
  uma H fixa é preciso um caminho que carregue o JSON, mais
  `tactical_width/height` proporcionais a 450x330 e
  `StatsStep(court_length_meters=15.0)`.
- **Detecções fora da quadra.** Banco, mesa e público são projetados fora dos
  0–15 × 0–11 m; falta o filtro por limites antes de contabilizar.

## Jogos 1 a 4

Segunda rodada, no mesmo ginásio e com a mesma câmera, usando só o caminho
manual: frame de mediana → cliques no `prepare_homography_points.py` →
`validate_manual_homography.py`. Sem refino por linhas.

Vídeos: `Jogo1_ICP_vs_JICS`, `Jogo2_GUARANI_vs_FÚRIA_B`, `Jogo3_FÚRIA_vs_ABPB` e
`Jogo4_GUARANI_vs_JICS`, os quatro em `videos/`, 640x360.

### Resultado

Erro dos cliques contra a homografia ajustada por mínimos quadrados, com o
template a 30 px/m:

| jogo | pontos usados | erro médio | pior ponto | determinante | cobertura no frame |
|---|---|---|---|---|---|
| Jogo1 | 7 | 8,1 cm | 11,2 cm | +12,9 | 89,1 % |
| Jogo2 | 7 | 8,7 cm | 10,8 cm | +9,3 | 89,9 % |
| Jogo3 | 6 | 7,5 cm | 11,8 cm | +11,9 | 89,5 % |
| Jogo4 | 6 | 7,5 cm | 11,8 cm | +11,9 | 89,5 % |

Determinante positivo nos quatro: **sem flip**.

Jogo3 e Jogo4 terminaram com o mesmo conjunto de pontos válidos, então têm a
mesma H — a câmera não muda entre os jogos, e os cliques foram reaproveitados.

**Medida independente dos cliques:** projetando os pixels da linha de 3 pintada
e medindo o raio a partir do centro da cesta, no trecho central do arco (60° a
120°, onde não há outra marcação cruzando):

| jogo | Jogo1 | Jogo2 | Jogo3 | Jogo4 |
|---|---|---|---|---|
| raio medido (FIBA 6,75 m) | 6,74 m | 6,79 m | 6,74 m | 6,75 m |

Entre 1 e 4 cm da medida oficial, com cerca de mil pixels de linha por jogo.
Como só um clique (o topo do arco) toca o arco, isso é evidência independente de
que a escala e a perspectiva estão certas.

**Uma H serve para os quatro:** comparando cada H com a do Jogo1 numa grade de
1 m, a diferença é de 12 cm na mediana e no máximo 40 cm.

### Concordância com a calibração dos Jogos 11–16

As duas rodadas calibram o mesmo ginásio por caminhos diferentes, o que permite
uma validação cruzada:

| medida | resultado |
|---|---|
| diferença entre a H do Jogo1 e a H do Jogo11, na parte visível da quadra | mediana 18 cm, p90 33 cm, máx 50 cm |
| centro da cesta projetado no frame | (472, 254) pela H do Jogo1, (475, 252) pela do Jogo11 |

Três a quatro pixels de diferença na cesta, sendo que nenhuma das duas usou a
cesta como ponto. As duas leituras da quadra são a mesma quadra.

A rodada dos Jogos 11–16 é mais precisa (erro de 2 a 4 cm nas linhas, contra
8 cm nos cliques) porque ancora a H em ~3.100 pixels de linha pintada em vez de
6 ou 7 cliques. Para os Jogos 1–4, rodar o `refine_homography_lines.py` por cima
dos cliques deve reduzir o erro na mesma proporção.

### Arquivos

| arquivo | o que é |
|---|---|
| `assets/pontos_3x3_lpb_jogo1.json` … `jogo4.json` | os cliques válidos de cada jogo, frame 640x360 → template |
| `scripts/extract_reference_frame.py` | frame de mediana de um vídeo (apaga jogadores, limpa as linhas) |
| `videos/JogoN_*_ref.png` | frames de referência (não versionados) |
| `outputs/homografia/validacao_lpb_jogoN.mp4` | vídeo de conferência, vídeo + tático lado a lado (não versionado) |

### Como reproduzir

```powershell
$env:PYTHONPATH = "."

# 1. frame de referência de cada jogo
Get-ChildItem videos\Jogo*.mp4 | ForEach-Object { uv run python scripts/extract_reference_frame.py --video $_.FullName }

# 2. cliques (original = frame de referência, target = court_3x3_template.png)
uv run python scripts/prepare_homography_points.py

# 3. conferência dos pontos
uv run python scripts/show_homography_points.py --image videos/Jogo1_ICP_vs_JICS_ref.png --points assets/pontos_3x3_lpb_jogo1.json --field pontos_original

# 4. validação com detector
uv run python scripts/validate_manual_homography.py --video videos/Jogo1_ICP_vs_JICS.mp4 --points assets/pontos_3x3_lpb_jogo1.json --ransac-thresh 12 --max-frames 60 --output outputs/homografia/validacao_lpb_jogo1.mp4
```

Pontos clicados (todos no chão, todos em interseção de linha pintada): os dois
cantos do garrafão na linha de fundo, as duas pontas da linha de lance livre, o
canto do fundo do lado da cesta, a interseção da linha de 3 com o fundo desse
mesmo lado e o topo do arco de 3.

### Problemas encontrados

**1. Identificar qual quadra está em jogo foi o passo mais difícil.** O piso tem
a quadra 5x5 inteira, um trecho azul e um vermelho e marcações de outras
modalidades. Três interpretações diferentes foram testadas projetando o template
de volta no frame; só uma faz o garrafão, a linha de fundo e o arco baterem ao
mesmo tempo. O caminho que funciona é olhar o vídeo, ver para qual cesta as
equipes atacam e partir da linha de fundo embaixo dela.

**2. Cliques em marcação que não existe.** Nos quatro jogos foi marcado o canto
do limite de 11 m da quadra 3x3 (`y = 350` no template). Essa linha **não está
pintada** no ginásio — a 5x5 de lá tem 14 m até o meio de quadra. O ponto clicado
projetava a 9,65 m, 1,35 m de erro, e era o que mais degradava o ajuste. Foi
removido dos quatro JSONs.

**3. Clique na borda da imagem.** Nos Jogos 1, 3 e 4 havia um ponto marcado onde
o arco encontra a borda inferior do frame, que não é coordenada conhecida.
Removido.

**4. Topo do arco mal clicado nos Jogos 3 e 4.** O clique ficou 20 px do
esperado — como a câmera é a mesma do Jogo1, dá para comparar ponto a ponto entre
jogos e pegar esse tipo de erro. Removido nos dois.

**5. O limiar do RANSAC a 5 px é apertado demais para 640x360.** Com os 7 pontos
bons do Jogo1 ele ainda descartava um, e o pior ponto ia de 11 cm para 43 cm. A
1 px ≈ 3 cm no template, 5 px exige precisão de clique que a resolução não
oferece. Foi adicionado `--ransac-thresh` ao script; nos vídeos da LPB use 12.

**6. Quadra cortada pelo enquadramento (≈ 11 %).** Mesma limitação dos Jogos
11–16: a lateral do lado da câmera e o canto próximo do fundo ficam fora do
frame, e a tarja do placar cobre um pedaço do piso.

**7. `--video` aceitando PNG sem reclamar.** Passar o frame de referência no
lugar do vídeo fazia o script quebrar só lá na frente, com
`frame_rate must be a finite positive value`. Agora ele para na hora com a
mensagem certa.

**8. Espelhamento não é detectado pelo ajuste.** Trocar os lados da quadra na
marcação mantém os inliers e o erro idênticos — testado com os pontos do cenário
outdoor: 9/9 e 1,53 px nos dois casos. Só o sinal do determinante denuncia. O
script agora avisa; nos quatro jogos deu positivo.

## Comparação com o cenário outdoor

| item | outdoor (`IMG_0106.MOV`) | LPB (Jogos 11–16) | LPB (Jogos 1–4) |
|---|---|---|---|
| resolução usada | 1280x720 | 640x360 | 640x360 |
| câmera | tripé, de frente para a cesta, alta | celular, lateral, do lado da cesta em jogo | a mesma dos Jogos 11–16 |
| pontos clicados | 9, erro médio in-sample 5,1 cm | 8 no Jogo11, 7–23 cm contra a H final (erro de clique) | 6 ou 7 por jogo, erro médio 7,5–8,7 cm |
| âncora da H | só os cliques | cliques + ~3.100 pixels das linhas pintadas | só os cliques |
| erro nas linhas | não medido | arco 6,72–6,82 m (FIBA 6,75), fundo 2 cm, garrafão 3–4 cm | arco 6,74–6,79 m |
| flip | não | não | não (determinante +9,3 a +12,9) |
| cobertura no frame | 1 canto 23 px fora | 88 % (lateral do lado da câmera fora) | 89 % |
| marcações sobrepostas | não (quadra isolada) | sim — futsal e handebol sobre o basquete; linha de 3 é a tracejada | sim; identificar a quadra em jogo foi o passo mais caro |
| linhas a 11 m | pintadas | inexistentes; sem pontos longe do arco | inexistentes; foram clicadas por engano e removidas |
| jogos cobertos | 1 vídeo | 6 jogos com uma H (diferença ≤ 23 cm) | 4 jogos (diferença entre eles ≤ 40 cm) |

Os três usam o mesmo template, o mesmo formato de JSON de pontos, a mesma
convenção de coordenadas e o mesmo `validate_manual_homography.py`; a diferença
está nos dados de entrada e no refino pelas linhas.

O que o outdoor tem de melhor é a **quadra isolada** e a **resolução**: linha
única, sem ambiguidade, e 1 px valendo metade do que vale na LPB. O erro de 5 cm
lá é quase todo erro de clique. Na LPB, o mesmo procedimento manual dá 8 cm, e
só o refino pelas linhas leva para 2 a 4 cm.

O que a LPB tem de melhor é a **câmera fixa entre jogos**: uma calibração serve
para vários jogos, o que não se pode assumir no outdoor (cada gravação é um
posicionamento novo do tripé).

## Pontos de melhoria

Em ordem de impacto:

1. **Ligar a homografia fixa ao pipeline.** É o que falta para tudo isto virar
   estatística. Hoje o `HomographyStep` só monta H a partir de keypoints por
   `class_id`; falta um caminho que carregue a H de um JSON, mais
   `tactical_width/height` proporcionais a 450x330 e
   `StatsStep(court_length_meters=15.0)` no lugar dos 28 m fixos.
2. **Filtrar detecções fora da quadra.** Banco, mesa, público e a quadra de trás
   são projetados fora dos 0–15 × 0–11 m. Descartar por limites antes de
   contabilizar resolve a maior parte do ruído nas estatísticas.
3. **Rodar o refino por linhas nos Jogos 1–4.** O `refine_homography_lines.py` já
   existe e reduziu o erro de 8 cm para 2–4 cm nos Jogos 11–16. É o ganho mais
   barato de precisão, porque não depende de remarcar nada.
4. **Unificar o formato do que é entregue.** Os Jogos 11–16 entregam `H_*.json`
   (matriz + metadados) e os Jogos 1–4 entregam cliques
   (`pontos_original`/`pontos_target`). O pipeline vai querer um formato só —
   provavelmente a matriz com metadados, com os cliques guardados como
   procedência.
5. **Regra de marcação escrita.** Só interseção de linha pintada, nunca borda da
   imagem, nunca linha que não existe no piso. Os três tipos de erro encontrados
   nos Jogos 1–4 caem com essa regra.
6. **Marcar em resolução maior, se existir.** Os vídeos vieram a 640x360; se a
   transmissão original for maior, marcar nela e escalar a H reduz o erro de
   clique proporcionalmente.
7. **Conferir a câmera a cada novo lote.** A suposição de câmera fixa vale para
   os jogos testados, mas precisa ser verificada em cada gravação nova — o
   overlay do `validate_manual_homography.py` resolve em um minuto.
