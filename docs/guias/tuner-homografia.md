# Guia de uso — calibrando a quadra com o `homography_tuner`

O `scripts/homography_tuner.py` cria a homografia que leva a imagem da câmera
para a **meia quadra FIBA 3x3 em metros** (template de 30 px/m). Você posiciona
a quadra mais ou menos no lugar, aperta **`A`** e o tuner termina o encaixe
sozinho pelas linhas brancas do chão. Uma nota, sem depender dos seus cliques,
mostra quanto as linhas encaixam.

> Os prints deste guia são do `Jogo12_OLIMPO_vs_MANÍACOS` (LPB). Para os
> números medidos e o histórico das mudanças, veja
> [issue-20-entregas-marco.md](../relatorios/dupla2-thiago-marco/issue-20/issue-20-entregas-marco.md).
>
> Todos os comandos rodam de dentro de `backend/ai/` (`cd backend/ai`); os
> caminhos `videos/`, `assets/` e `frames/` são relativos a essa pasta.

## Resumo em 30 segundos

```bash
uv run python scripts/homography_tuner.py --video "videos/SEU_VIDEO.mp4"
```

1. Arraste a moldura amarela até os cantos da quadra ficarem **perto** do lugar certo (erro de até ~1 m).
2. Aperte **`A`** (ajuste automático).
3. Confira a nota **Encaixe nas linhas**: com `EXCELENTE` ou `BOM`, está pronto.
4. Aperte **`S`** para salvar e **`ESC`** para sair.

A calibração vai para `assets/calibration/SEU_VIDEO.json`. Se você rodar o
mesmo comando de novo, o tuner abre essa calibração para continuar dela.

---

## 1. Abrindo o tuner

| Situação | Comando |
|---|---|
| Vídeo da LPB (câmera lateral, cesta à direita) | `uv run python scripts/homography_tuner.py --video "videos/Jogo12_OLIMPO_vs_MANÍACOS.mp4"` |
| Drone / outdoor (cesta em cima) | `uv run python scripts/homography_tuner.py --video "videos/IMG_0107.MOV" --basket-side top --ignore-bottom 0` |
| Já tenho um frame em imagem | `uv run python scripts/homography_tuner.py --image frames/meu_frame.png` |

O que acontece ao abrir com `--video`:

- O tuner junta 30 frames espalhados pelo vídeo e tira a **mediana**: os jogadores
  somem e fica só a quadra. O frame vai para `frames/homography/<video>_median.png`
  e é reaproveitado nas próximas vezes (`--refresh-frame` gera de novo).
- **O template precisa estar no mesmo sentido do vídeo.** Na LPB a cesta fica à
  direita da tela, que é o padrão (`--basket-side right`). No drone ela fica em
  cima (`top`). Se a quadra parecer "deitada" errado, a opção está trocada.
- `--ignore-bottom 0.12` (padrão) ignora a faixa de baixo do vídeo na nota,
  porque o placar da transmissão tem texto branco que parece linha. No drone,
  que não tem placar, use `0`.

Outras opções: `--start/--end` (trecho do vídeo usado na mediana, em segundos),
`--output-json` (outro destino), `--points-json` (começar de outra calibração,
por exemplo de outro jogo no mesmo ginásio). Veja todas com `--help`.

## 2. A janela

![Janela do tuner com as áreas principais numeradas](images/tuner/01-janela-geral.png)

1. **Câmera:** o frame do vídeo com a quadra projetada por cima (linhas
   coloridas) e os pontos/moldura que você arrasta. Os pontos podem ficar
   **fora da imagem**, e está certo: o canto da quadra que a câmera não
   enxerga é estimado.
2. **Template:** a meia quadra em metros. A cesta é o ponto vermelho.
3. **Encaixe nas linhas — a nota que importa.** É a distância típica (mediana)
   entre as linhas do desenho e as linhas brancas do chão, em centímetros de
   quadra:
   - `EXCELENTE`: menos de 10 cm
   - `BOM`: de 10 a 25 cm, já dá para usar
   - `REVISAR`: 25 cm ou mais
   - `AMBIGUO`: a nota parece boa, mas não é confiável (veja abaixo)
4. **Detalhes da nota.** "Linhas achadas" é quanto do desenho tem linha branca
   por perto. "90% < X cm" mostra os piores trechos. **"Nitidez"** diz quanto a
   nota piora se a quadra andar 50 cm: num encaixe de verdade, ela piora umas
   3 vezes (`3.0x` ou mais). Também traz a legenda das cores. **"Pontos: 4 (sem conferência: erro sempre 0)"** lembra
   que, com só 4 pontos, o erro nos cliques é sempre zero, mesmo com a
   calibração errada. Por isso a nota usa as linhas, e não os cliques.
5. **`[A] Ajuste auto`:** o atalho do ajuste automático. Os demais atalhos
   estão na tabela no fim do guia.
6. **Status:** o resultado da última ação. Fica **verde** quando deu certo e
   **vermelho** quando o tuner pede para você fazer algo.

## 3. Posicionando a quadra (passo manual)

Em uma calibração nova, a moldura começa nas bordas da imagem e a quadra
aparece toda torta. Isso é esperado.

![Modo moldura em uma calibração nova](images/tuner/05-modo-moldura.png)

1. **Moldura amarela (cantos `p0`–`p3`):** arraste cada canto até o canto
   correspondente da quadra no vídeo. Arrastar uma **aresta** move os dois
   cantos dela juntos; com `SHIFT`, a aresta anda só na perpendicular.
2. **Cantos `q0`–`q3` no template:** mostram a qual canto da quadra cada `p`
   corresponde. Ex.: `p1` vai para o canto que, no template, é `q1`.
3. **Modo atual:** `PROJECAO (M)` arrasta a moldura; `PONTOS (P)` arrasta
   pontos soltos. Troque com **`M`** e **`P`**.

Dicas:

- Não precisa acertar no milímetro: o objetivo é deixar as linhas do desenho
  **a menos de ~1 m** das linhas brancas. Comece pelo garrafão e pela linha de
  fundo, que são fáceis de reconhecer.
- Antes desse ponto, a nota não diz muito. Enquanto o desenho está longe, ele
  encosta em linhas aleatórias e a nota sai sem sentido. Guie-se pelo olho e
  só depois aperte `A`.
- Zoom: `+`/`-` no painel sob o mouse. Para mover a vista, arraste com o botão
  direito ou do meio, ou com `CTRL` + clique. `F` volta à vista inteira.
- Errou? `U` desfaz, e pode apertar várias vezes.

## 4. Ajuste automático (`A`)

Com a quadra perto do lugar, aperte **`A`**. Em menos de um segundo, o tuner
move os 4 cantos até as linhas do desenho caírem sobre as linhas brancas do
chão. O status mostra a nota antes e depois, por exemplo
`Ajuste automatico: 45 -> 14 cm`.

![Antes e depois do ajuste automático no Jogo12](images/tuner/02-antes-depois-ajuste.png)

Se gostar do resultado, **`S`** salva; se não, **`U`** desfaz.

### Entendendo as cores (`O` liga/desliga)

![Cores do encaixe depois do ajuste](images/tuner/03-cores-encaixe.png)

Cada trecho do desenho é pintado pelo erro até a linha branca mais próxima:
**verde** < 10 cm, **amarelo** < 25 cm, **vermelho** acima disso e **cinza**
sem linha por perto.

1. **Verde no garrafão e na linha de fundo:** encaixou. É aqui que se confere
   a calibração.
2. **Vermelho que não é erro:** o desenho tem a linha dos 11 m, mas no piso da
   LPB ela **não existe pintada** nesse ponto. Sem linha branca para encostar,
   o trecho fica vermelho mesmo com a calibração certa. A nota usa a mediana
   justamente para tolerar trechos assim.
3. **Arco perto da borda:** nas bordas do vídeo, a lente entorta um pouco a
   imagem e há linhas de outros esportes misturadas. Amarelo ou vermelho ali
   é normal enquanto o resto estiver verde.

Na dúvida, confira de olho se o desenho está sobre as linhas brancas no
garrafão, na linha de fundo e no arco perto da cesta.

### Quando o `A` não resolve: "AINDA LONGE"

O `A` é um **refinamento local**: ele procura linhas brancas só a poucos pixels
de cada linha do desenho. Se a quadra estiver muito fora do lugar, ele encosta
nas linhas **erradas** (de outro esporte ou da arquibancada) e para ali.

![Aviso quando o ajuste para longe do encaixe certo](images/tuner/04-aviso-ainda-longe.png)

1. **Aviso vermelho:** o ajuste melhorou a nota, mas ela continua em
   `REVISAR`. O tuner pede para você aproximar os cantos e tentar de novo.
2. **Nota ainda em `REVISAR`** (aqui, 84 cm).
3. **Desenho fora das linhas:** o garrafão projetado não bate com o do chão.

O que fazer: `U` para desfazer, arraste os cantos para mais perto (erro de até
~1 m) e aperte `A` de novo. Se você estragou uma calibração que estava boa,
`U` várias vezes volta a ela, e `R` recarrega a última versão salva.

Medido no Jogo12: a partir do encaixe certo, desloquei um canto de cada vez
(4 cantos, 2 direções) e apertei `A`:

| Canto deslocado | O `A` volta para o encaixe certo? |
|---|---|
| 0,5 m | 8 de 8 (a até 12 cm do encaixe certo) |
| 1 m | 7 de 8 (um parou em 27 cm, `REVISAR`) |
| 2 m | 4 de 8 |
| 3 a 4 m | 0 de 16 |

Uma busca na imagem inteira foi testada e descartada: ela "encaixou" a quadra
em cima da arquibancada, porque as bordas dos degraus também parecem linhas
brancas.

### Nota `AMBIGUO`: boa por acaso

A nota mede a distância até a linha branca **mais próxima**. Em frames com muita
textura clara, como árvores, prédios e piso de pedra, há "linha" em todo lugar, e
até uma quadra totalmente fora do lugar tiraria nota boa. Por isso o tuner
também exige **nitidez**: deslocar a quadra 50 cm precisa piorar a nota. Se não
piora, o veredito é `AMBIGUO`.

![Drone com a moldura ainda nas bordas: nota 13 cm, mas AMBIGUO](images/tuner/06-ambiguo-drone.png)

1. **13 cm, mas `AMBIGUO`:** a moldura ainda está nas bordas da imagem e a
   quadra está toda errada. Sem a checagem de nitidez, isso apareceria como `BOM`.
2. **Nitidez 0.8x:** deslocar a quadra não piorou a nota, sinal de que ela está
   encostando em textura, não nas linhas da quadra.
3. **Desenho sobre árvores e prédio:** confirma que a nota não vale nada aqui.

O que fazer: posicione a quadra pelo olho e só então confie na nota. Também
vale só a linha do chão com a **mesma direção** do trecho do desenho, o que
evita grudar em linhas cruzadas de outros esportes.

## 5. Salvando e usando a calibração

`S` grava `assets/calibration/<video>.json` com:

- `homography_matrix`: câmera → template, em px do template (30 px = 1 m);
- `pontos_original` / `pontos_target`, `projection_editor`: para reabrir e continuar;
- `imagem_original`, `imagem_target`, `video_original`: caminhos relativos ao repositório;
- `line_fit`: a nota de encaixe no momento do salvamento (`median_m`, `sharpness`, `verdict`...).

Para ver a calibração aplicada no vídeo inteiro (jogadores no minimapa), use
`scripts/test_manual_homography_video.py`.

## Atalhos

| Tecla | Faz |
|---|---|
| `A` | Ajuste automático pelas linhas |
| `O` | Liga/desliga o desenho colorido sobre a câmera |
| `M` / `P` | Modo moldura (projeção) / modo pontos |
| `N` | Novo par de pontos: clique na câmera e depois no template (`X` cancela) |
| `D` | Apaga o ponto sob o mouse |
| `K` | Puxa os pontos para a linha branca mais próxima (modo pontos) |
| `1` `2` `3` | Template normal / câmera projetada no template / comparação |
| `[` `]` | Opacidade da sobreposição |
| `+` `-` `F` | Zoom no painel sob o mouse / vista inteira |
| `L` | Painéis lado a lado ou empilhados |
| `U` | Desfaz |
| `R` | Volta à calibração carregada (não é ajuste) |
| `S` | Salva |
| `ESC` | Sai (não salva sozinho) |

## Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| Quadra espelhada ou girada | `--basket-side` errado: `right` na LPB, `top` no drone. |
| "Já existe uma calibração em ..., feita sobre '...' e agora o template é '...'" | O JSON salvo usa outro template. Use `--output-json` com outro nome ou o mesmo `--basket-side` de antes. |
| Nota `AMBIGUO` | A nota encosta em textura (árvores, prédio). Posicione a quadra pelo olho; veja a seção do `AMBIGUO`. |
| Nota `SEM LINHAS` | Quase nada do desenho caiu dentro do frame. Aproxime a moldura da quadra. |
| Nota ruim com o desenho visivelmente certo | Linhas não pintadas, gente parada sobre elas ou placar no meio. Confira as cores; se o garrafão e a linha de fundo estão verdes, está bom. |
| Frame com jogadores "fantasmas" | O trecho do vídeo tem gente parada. Use `--start/--end` em um trecho com movimento e `--refresh-frame`. |
