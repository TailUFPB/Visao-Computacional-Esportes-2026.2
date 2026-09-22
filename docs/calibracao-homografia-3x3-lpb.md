# Calibração de homografia 3x3 — vídeos da LPB (ginásio, câmera fixa)

**Data:** 21/09/2026
**Branch:** `feature/validacao-pipeline/pedro-joao`
**Vídeos:** Jogos 11 a 16 da LPB (`CourtSlicer/videos_saida/JogoNN_*/trecho_XX.mp4`), 640x360, 30 fps, transmissão por celular

Este documento cobre **só o cenário da LPB**. O cenário outdoor está em
`calibracao-homografia-3x3-drive.md`; a última seção compara os dois. Template,
sistema de coordenadas, `dst_homo_3x3.json` e scripts são os do cenário outdoor
— nada foi regerado.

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

## Comparação com o cenário outdoor

| item | outdoor (`IMG_0106.MOV`) | LPB (Jogos 11–16) |
|---|---|---|
| resolução usada | 1280x720 | 640x360 |
| câmera | tripé, de frente para a cesta, alta | celular, lateral, do lado da cesta em jogo |
| pontos clicados | 9, erro médio in-sample 5,1 cm | 8 no Jogo11, 7–23 cm contra a H final (erro de clique) |
| âncora da H | só os cliques | cliques + ~3.100 pixels das linhas pintadas |
| erro nas linhas | não medido | arco 6,72–6,82 m (FIBA 6,75), fundo 2 cm, garrafão 3–4 cm |
| flip | não | não |
| cobertura no frame | 1 canto 23 px fora | 88 % (lateral do lado da câmera fora) |
| marcações sobrepostas | não (quadra isolada) | sim — futsal e handebol sobre o basquete; linha de 3 é a tracejada |
| linhas a 11 m | pintadas | inexistentes; sem pontos longe do arco |
| jogos cobertos | 1 vídeo | 6 jogos com uma H (diferença ≤ 23 cm) |

Os dois cenários usam o mesmo template, o mesmo JSON de pontos, a mesma
convenção de coordenadas e o mesmo `validate_manual_homography.py`; a diferença
está só nos dados de entrada e no refino pelas linhas, que também serve para o
outdoor se alguém quiser medir o erro dele nas linhas em vez de nos cliques.
