# Calibração da quadra 3x3 — o que descobrimos — Dupla 3

Issue #15. Marcação manual dos pontos de homografia na meia quadra 3x3, num
frame da LPB e num frame do vídeo outdoor, com homografia fixa (câmera fixa
nos dois cenários).

- **Data:** 22/09/2026
- **Máquina:** macOS (Apple Silicon), CPU/MPS, sem GPU NVIDIA
- **Vídeos:** `Jogo5_DREHER_TEAM_vs_ARENA_CASTELO` (LPB, 1280x720) e `IMG_0115.MOV` (outdoor/drone, 3840x2160)
- **Frames processados:** 300 por vídeo

## Resumo

A calibração saía torta, com a projeção "saindo para fora" da quadra e poucos
inliers no RANSAC. Achamos três problemas, em ordem de impacto:

| # | Problema | Onde | Status |
|---|---|---|---|
| 1 | O `half_court_3x3.png` não é uma quadra 3x3: é meia quadra de 5x5 e está fora de escala | template | corrigido com template novo |
| 2 | Pontos marcados na target em lugares que não existem na geometria da quadra | marcação | pontos refeitos |
| 3 | O teste de "dentro da quadra" usava o fecho dos pontos marcados, não a quadra | `apply_fixed_homography.py` | corrigido, com teste |

Com os mesmos 8 cliques no frame do drone, só trocando o template, o erro médio
de reprojeção caiu de **39 cm para 11 cm** em unidades de quadra (9,07 px no
template antigo, que tem 23,1 px/m, contra 2,69 px no novo, que tem 25 px/m).

O detector de jogadores nunca foi o problema: na LPB ele acha 17 pessoas por
frame e o tracker mantém todas as 17.

## 1. O template estava errado

O `half_court_3x3.png` tem círculo central, 13,4 m de profundidade e garrafão
de 3,6 m de largura. Uma quadra 3x3 oficial tem 15 x 11 m, garrafão de
4,9 x 5,8 m e não tem círculo central. Ou seja, o template é meia quadra de
5x5, e mal proporcionada.

A prova é a razão cruzada de quatro pontos alinhados na linha de fundo
(canto, canto do garrafão, canto do garrafão, canto). Ela não muda com a
perspectiva, então serve para comparar o frame com o template sem depender de
calibração nenhuma:

| Origem dos quatro pontos | Razão cruzada |
|---|---|
| Frame do drone | 1,345 |
| Quadra FIBA 3x3 real | 1,347 |
| `half_court_3x3.png` | 1,605 |

O frame casa com a quadra real e não casa com o template. **Nenhuma homografia
consegue encaixar os cantos da quadra e os cantos do garrafão ao mesmo tempo
nesse template.** É por isso que o RANSAC descartava metade dos pontos: não
existe solução boa, e ele escolhia um subconjunto e jogava o resto fora.

Desenhamos um template em escala com as medidas oficiais:

![Os dois templates](templates.png)

- `scripts/draw_court_3x3.py` gera `assets/court_3x3_fiba.png` (295x395 px, 25 px/m) e `assets/court_3x3_fiba_keypoints.json` com os pontos-chave nomeados.
- Medidas usadas: quadra 15 x 11 m, garrafão 4,9 x 5,8 m, círculo do lance livre r = 1,8 m, linha de 3 com r = 6,75 m a partir do centro do aro (1,575 m da linha de fundo) e retas a 0,9 m das laterais, meia-lua sem carga r = 1,25 m.

## 2. Os pontos da marcação

### Drone (`IMG_0115`)

Os cliques no frame estavam bons, quase todos a poucos pixels do cruzamento
real. O problema estava do lado da target:

- Os pontos 1 a 6 (a linha de perto) foram marcados na borda `x ≈ 2` do template. No 3x3 essa linha fica a 11 m da linha de fundo, e não na borda.
- Os pontos 15 e 16 (cantos do lance livre) estavam ~55 px fora do lugar na target.
- Os pontos 2, 3, 4, 5, 7, 14, 17 e 18 ficam no meio de linhas, sem cruzamento nenhum. Ponto no meio de uma linha não prende a homografia: ele desliza ao longo dela.

Marcação nova, 8 pontos, em `assets/homography_points/joao/drone_fiba.json`:

| ID | No frame | Na target | Confiança |
|---|---|---|---|
| 1 | Linha de fundo com lateral esquerda (857, 1249) | (285, 10) | alta |
| 2 | Linha de fundo com lateral direita (2678, 1173) | (285, 385) | alta |
| 3 | Linha de fundo com lado esquerdo do garrafão (1511, 1222) | (285, 136.25) | alta |
| 4 | Linha de fundo com lado direito do garrafão (2106, 1197) | (285, 258.75) | média, escondido por um jogador |
| 5 | Lance livre, canto esquerdo (1498, 1438) | (140, 136.25) | alta |
| 6 | Lance livre, canto direito (2293, 1398) | (140, 258.75) | alta |
| 7 | Canto de perto à esquerda (90, 1987) | (10, 10) | alta |
| 8 | Canto de perto à direita (3716, 1712) | (10, 385) | alta |

O ponto 4 está atrás das pernas de um jogador; a posição foi obtida estendendo
a linha do garrafão até a linha de fundo (o clique original estava ~24 px fora).
Os cantos da linha de 3 na linha de fundo, (980, 1245) e (2577, 1178),
servem para conferir, mas não entram como pares: ficariam alinhados demais com
os outros na mesma linha.

![Drone, antes e depois](drone-antes-depois.jpg)

### LPB (`Jogo5`)

Dois problemas a mais nesse frame:

- A imagem carregada como target não era o template, e sim a captura de tela com os pontos amarelos (`~/Downloads/Pasted 2026-09-22 at 10.03.11 AM.png`, 2x o tamanho do template).
- Os pontos 5, 6 e 7 não são cantos de quadra: 5 é a borda entre o piso azul e o vermelho, 6 é chão vermelho sem linha, e 7 não fica na linha de fundo (em x = 1279 a linha de fundo está em y ≈ 555).

A cesta em uso é a suspensa à direita, e a linha de fundo passa pelo canto
inferior direito do frame. O piso tem linhas de vários esportes, e o arco
grande que atravessa a imagem **não** é a linha de 3 do basquete. Sobram
quatro cruzamentos confiáveis: os cantos do garrafão. Tiramos os quatro por
interseção de retas ajustadas nos pixels brancos de um frame mediano do jogo
(o mediano não tem jogadores), o que é mais preciso que clicar.

Marcação nova, em `assets/homography_points/joao/lpb_fiba.json`:

| ID | No frame | Na target | Confiança |
|---|---|---|---|
| 1 | Linha de fundo com lado de baixo do garrafão (1123.7, 705.0) | (285, 258.75) | alta |
| 2 | Linha de fundo com lado de cima do garrafão (1306.9, 530.2) | (285, 136.25) | alta |
| 3 | Lance livre com lado de cima (829.4, 421.5) | (140, 136.25) | alta |
| 4 | Lance livre com lado de baixo (569.4, 494.6) | (140, 258.75) | alta |
| 5 | Ponto mais alto da meia-lua sob a cesta (908.2, 507.5) | (214.4, 197.5) | média, cai 25 cm fora |

Dois detalhes que importam para quem for remarcar:

- **O ponto 2 fica fora do frame** (x = 1306.9 num vídeo de 1280 px de largura). A ferramenta não deixa clicar fora da imagem, então esse par só entra pelo JSON. A homografia aceita sem problema, porque o ponto vem de interseção de retas.
- Com 4 pontos a homografia é exata e não sobra resíduo para conferir. Usamos a meia-lua sem carga como ponto de verificação: ela cai a 25 cm do previsto, o que dá uma ideia da ordem do erro.

![LPB, antes e depois](lpb-antes-depois.jpg)

## 3. O teste de "dentro da quadra" estava errado

O `apply_fixed_homography.py` classificava jogador dentro/fora usando o fecho
convexo dos pontos marcados no template. Na LPB os pontos marcados são os
quatro cantos do garrafão, então a "quadra" virou o garrafão, e quase todo
mundo aparecia como fora (caixa vermelha). No drone passava despercebido,
porque a marcação inclui os quatro cantos da quadra.

| Área usada como "quadra" | Pessoas dentro por frame (LPB, 120 frames) |
|---|---|
| Fecho dos pontos marcados (o garrafão) | 0,2 |
| Quadra inteira, 15 x 11 m | 8,3 |

Correção: a região passou a ser o contorno das linhas mais externas do próprio
template (`court_region`, em `src/homography/fixed_homography.py`), com 3
testes escritos antes da implementação. Os 12 testes de `tests/` passam.

| | Antes | Depois |
|---|---|---|
| LPB, dentro da quadra | 8,4% | 48,1% |
| Drone, dentro da quadra | 51,3% | 51,6% |

## Resultado com os pontos novos

A coluna que importa é a última: ela mede o ajuste usando **todos** os pares
marcados, então mostra se a marcação é coerente consigo mesma. O erro nos
inliers engana, porque é calculado só nos pontos que o RANSAC decidiu manter.

| | Pares | Inliers RANSAC | Erro nos inliers | Erro com todos os pares |
|---|---|---|---|---|
| Drone, pontos antigos + template antigo | 18 | 8/18 | 1,60 px | 17,8 px (~77 cm) |
| Drone, pontos novos + template FIBA | 8 | 6/8 | 0,17 px | 2,69 px (~11 cm) |
| LPB, pontos antigos + captura | 7 | 4/7 | 0,00 px | 12,8 px (~55 cm) |
| LPB, pontos novos + template FIBA | 5 | 4/5 | 0,00 px | 1,99 px (~8 cm) |

Os pontos descartados pelo RANSAC nas versões novas são esperados e não são
erro de marcação: no drone são os dois cantos do lance livre, a ~5 px (20 cm)
do ajuste, no limiar de 5 px do script; na LPB é o ponto de verificação da
meia-lua.

## Comparação entre os dois cenários

| item | LPB (`Jogo5`, indoor) | Drive (`IMG_0115`, outdoor) |
|---|---|---|
| Resolução | 1280x720 | 3840x2160 |
| Câmera | lateral, alta, fixa | elevada atrás da quadra, fixa |
| Quadra no enquadramento | parcial: um canto do garrafão cai **fora** do frame (x = 1306,9) | inteira, com folga |
| Piso | linhas de basquete, futsal e handebol sobrepostas | só a quadra 3x3 |
| Linha de 3 | o arco grande do piso **não** é a de basquete; a real não dá para usar | pintada e visível, casa com o arco de 6,75 m |
| Cesta | suspensa, quase de perfil, acima da arquibancada | poste atrás da linha de fundo, visível |
| Pontos confiáveis | 4, todos no garrafão | 8, distribuídos pela quadra |
| Ponto de verificação | meia-lua sem carga, erra 25 cm | cantos da linha de 3 na linha de fundo |
| Erro da calibração | ~8 cm | ~11 cm |
| Reuso entre vídeos | a câmera fica no mesmo lugar entre jogos do torneio, então uma H serve para vários | cada gravação do dataset é um posicionamento novo |

O outdoor é o cenário fácil: quadra isolada, sem ambiguidade de qual linha é
qual, todos os cantos visíveis e 1 px valendo bem menos em metros. Mesmo assim
o erro dele ficou um pouco maior (11 cm contra 8 cm), e o motivo é o que cada
número mede: na LPB os 4 cantos do garrafão vêm de interseção de retas
ajustadas em centenas de pixels, e com 4 pontos o ajuste é exato, sem resíduo.
No drone são 8 cliques manuais, e o resíduo aparece. Ou seja, **o erro menor
da LPB não quer dizer calibração melhor** — quer dizer menos pontos para
discordar entre si. A calibração da LPB é mais frágil: qualquer erro nos 4
pontos vai direto para a homografia, sem nada para denunciar.

O caminho que deu mais precisão na LPB foi ancorar nas linhas pintadas em vez
de clicar. Vale repetir isso no drone, se precisarmos de mais precisão.

## Sobreposição com o PR #12

O PR #12 (`feature/validacao-pipeline/pedro-joao`, dupla do Pedro e João
Sampaio) chegou à **mesma conclusão de forma independente**, em outro vídeo
outdoor (`IMG_0106.MOV`) e em outros jogos da LPB: o template do repositório
não está em escala e por isso a homografia não fecha. Lá o template analisado
foi o `Background_2.png` (garrafão de ~3,2 m, lance livre a 5,1 m); aqui foi o
`half_court_3x3.png` (garrafão de 3,6 m, profundidade de 13,4 m).

Eles também já geraram um template 3x3 em escala por código:
`assets/court_3x3_template.png` + `assets/dst_homo_3x3.json`, via
`scripts/make_3x3_template.py`. **A geometria é a mesma do nosso**: 15 x 11 m,
garrafão 4,90 x 5,80, arco de 6,75 m, cesta a 1,575 m da linha de fundo. As
diferenças são só de convenção:

| | Nosso (`court_3x3_fiba.png`) | PR #12 (`court_3x3_template.png`) |
|---|---|---|
| Escala | 25 px/m | 30 px/m |
| Margem | 10 px | 20 px |
| Eixos | x = profundidade (fundo à direita), y = largura | x = largura, y = profundidade (fundo em cima) |

A conversão de um para o outro é direta. Dado um ponto `(x, y)` no nosso
template:

```
x_pr12 = 20 + (y      - 10) * 1.2
y_pr12 = 20 + (285.0  - x ) * 1.2
```

**Não faz sentido o repositório ficar com dois templates 3x3 em escala.** A
sugestão é consolidar no do PR #12, que entrou primeiro e já vem com o JSON de
pontos nomeados no formato que o pipeline espera (`dst_homo`), e remarcar os
nossos pontos contra ele com a conversão acima. Não fizemos isso ainda porque
o PR #12 está aberto, e os arquivos dele não estão nesta branch.

O que temos aqui e não está no PR #12:

- Os **nossos dois vídeos** (`IMG_0115` e `Jogo5`), que são os atribuídos a esta dupla.
- O `scripts/apply_fixed_homography.py`, que **usa** a homografia manual ponta a ponta (projeta jogador na quadra tática e gera vídeo), com a correção do `court_region`. O PR #12 registra que a calibração ainda não é consumida pelo pipeline; este script é um caminho para isso.
- O achado dos **ids de classe do detector deslocados em 1**.

O PR #12 tem coisas que valem para nós: o refino por linhas pintadas, o aviso
de espelhamento pelo determinante, o `--ransac-thresh` e a correção do
`cv2.imread` com acento no caminho, no Windows.

## Arquivos

Código e artefatos:

- `scripts/draw_court_3x3.py`, `assets/court_3x3_fiba.png`, `assets/court_3x3_fiba_keypoints.json` — template em escala.
- `assets/homography_points/joao/drone_fiba.json`, `lpb_fiba.json` — marcação nova.
- `assets/homography_points/joao/drone.json`, `lpb.json` — marcação antiga, salva antes da correção, para comparação.
- `src/homography/fixed_homography.py` — `court_region` nova; `tests/test_fixed_homography.py` — 12 testes.

Vídeos (não versionados, ficam em `outputs/homography/`):

- `comparacao/drone_antes_depois.mp4` e `comparacao/lpb_antes_depois.mp4` — antes em cima, depois embaixo, mesmos frames.
- `torto/` e `corrigido/` — cada versão separada, em H.264.

Como reproduzir:

```sh
uv run python scripts/draw_court_3x3.py assets/court_3x3_fiba.png assets/court_3x3_fiba_keypoints.json

uv run python scripts/apply_fixed_homography.py \
    --points assets/homography_points/joao/lpb_fiba.json \
    --video videos/Jogo5_DREHER_TEAM_vs_ARENA_CASTELO.mp4 --max-frames 300 --no-display

uv run --with pytest python -m pytest -q tests
```

## Achado separado: ids de classe do detector deslocados em 1

O `src/detectors/players/classes.py` não bate com o checkpoint
`rfdetr-m-basketball.pth`. O modelo foi treinado no formato Roboflow, em que o
id 0 é a superclasse do dataset e as 10 classes reais começam em 1. O arquivo
lista 11 classes começando em 0, com um `player-box-out` que o modelo não tem.

| Id do modelo | Classe real | O código lê como | Entra na contagem de jogadores? |
|---|---|---|---|
| 3 | número da camisa | `player` | sim, errado |
| 4 | player | `player-in-possession` | sim, por sorte |
| 5 a 7 | possession / jump shot / layup | deslocado em 1 | sim |
| 8 | shot block | `player-box-out` | **não** |
| 9 e 10 | referee / rim | referee / rim | certo |

É por isso que quase toda caixa aparece rotulada como `player-in-possession` e
que caixas do tamanho de um número de camisa entram como jogador. Para a
homografia isso quase não muda nada, mas afeta a detecção de arremesso e a
atribuição de time, que usam os mesmos ids. **Não mexemos nesse arquivo.**
Precisa decidir em grupo: corrigir o mapeamento e verificar quem depende dele,
ou abrir uma issue separada.

## O que falta decidir

1. **Adotar o template em escala** (`court_3x3_fiba.png`) no lugar do `half_court_3x3.png`. Muda o que o pipeline e o relatório usam, então é decisão da dupla e de quem cuida do pipeline.
2. **Ids de classe do detector**: corrigir agora ou issue separada.
3. **Ferramenta de marcação** (`prepare_homography_points.py`): hoje não tem como carregar um JSON já salvo, e não deixa marcar ponto fora da imagem. As duas coisas atrapalharam esta calibração.
