# Entrega de Marco — issue #20 (homografia semiautomática)

Branch: `feature/homografia/tuner-semiautomatico`. Esta parte cuida da
**experiência de uso** do `scripts/homography_tuner.py`, da **precisão** da
calibração e de **reduzir o trabalho manual**: o usuário aproxima a quadra e o
tuner termina o encaixe sozinho.

- Como usar: [tuner-homografia.md](../../../guias/tuner-homografia.md)
- Caminhos de código e de assets abaixo são relativos a `backend/ai/`.
- Estado: em andamento. Os números abaixo foram medidos localmente em
  16/10/2026.

## Resumo

| Antes | Agora |
|---|---|
| Extrair um frame à mão, passar 3–4 caminhos na linha de comando | `--video` basta: o frame sem jogadores sai sozinho e a saída vai para `assets/calibration/<video>.json` |
| Template `Background_2.png` sem escala: os metros estavam errados | Meia quadra FIBA 3x3 a 30 px/m, no mesmo sentido do vídeo (`--basket-side`) |
| "Erro médio 0,00 m — EXCELENTE" com 4 pontos, qualquer que fosse a calibração | Nota pelas linhas brancas do chão, independente dos cliques, com cores no desenho |
| Encaixe 100% manual | Tecla `A`: ajuste automático pelas linhas, em menos de 1 s |
| LPB Jogo12: 45 cm (manual) | 14 cm com o `A`, a 4,6 cm da calibração do João |
| Drone: 7 cm, arco de 3 pontos fora | 3 cm com o `A`; outro vídeo do mesmo local sai sem clique |

## 1. Problemas encontrados no que existia

1. **`Background_2.png` é a quadra inteira 5x5 e não está em escala.** O tuner e o
   avaliador convertiam pixels em metros como se a imagem inteira tivesse
   15 × 11 m. Todo resultado em metros feito sobre ela está errado. O PR #12 do
   João já apontava isso.
2. **O erro nos pontos clicados não mede precisão.** A homografia é calculada a
   partir desses mesmos pontos; com 4 pontos (8 graus de liberdade), o erro é
   **sempre zero**. Daí o "0,00 m EXCELENTE" que aparecia em calibrações erradas.
3. **Os números do guia antigo não valem**
   ([calibracao-e-avaliacao-homografia.md](../../../guias/calibracao-e-avaliacao-homografia.md)):
   1,1 cm na LPB é o erro nos próprios 8 pontos do ajuste, e 625,8 m no drone
   vem de uma homografia degenerada.
4. **Uso trabalhoso:** caminhos absolutos dentro dos JSONs, frame extraído à mão,
   template no sentido errado para a LPB (cesta em cima, enquanto no vídeo ela
   fica à direita) e acentos quebrando caminhos no Windows e textos na tela.

## 2. O que mudou

### Uso

- **`--video`** (`src/homography/reference_frame.py`): faz a mediana de 30 frames
  espalhados pelo vídeo, o que tira os jogadores, e salva o resultado em
  `frames/homography/<video>_median.png`, reaproveitado nas próximas vezes.
  Também tem `--start/--end`, `--median-frames` e `--refresh-frame`.
- **Saída automática** em `assets/calibration/<video>.json`. Se o arquivo já
  existe, o tuner continua dele. Se ele foi feito sobre outro template, o tuner
  dá um erro claro em vez de misturar.
- **Caminhos relativos ao repositório** no JSON, que passa a guardar também o
  `video_original`. A leitura de imagens funciona com acentos (Windows).
- **Template no sentido do vídeo:** `--basket-side right` (LPB, padrão), `top`
  (drone) ou `left`. Os templates `_right`/`_left` foram gerados por
  `scripts/make_3x3_template.py --basket-side`, e o original do João (`top`)
  foi mantido.
- **Escala lida do JSON do template** (30 px/m). Numa calibração nova, a moldura
  começa nos cantos da quadra.
- **Status** com até 3 linhas, sem acentos quebrados ("MODO PROJE????O") e em
  vermelho quando o tuner pede uma ação.

### Precisão: nota de encaixe nas linhas (`src/homography/line_fit.py`)

Cada trecho das linhas do template é projetado no frame. Em seguida, buscamos a
linha branca mais próxima **com a mesma direção** (tolerância de ~20°) e
levamos essa distância de volta para a quadra, em metros. A nota é a
**mediana**: trechos sem linha por perto contam como erro infinito, e ela
tolera minorias, como linhas não pintadas ou gente parada.

- Vereditos: `EXCELENTE` < 10 cm, `BOM` < 25 cm, `REVISAR` acima.
- **`AMBIGUO`:** a nota é boa, mas deslocar a quadra 50 cm quase não a piora
  ("nitidez" abaixo de 1,5×). É o caso de textura (árvores, prédio, piso de
  pedra), que tem "linha" em todo lugar.
- Frames grandes (4K do drone) são reduzidos para no máximo 1280 px na
  detecção; a nota não depende da resolução.
- Desenho colorido por trecho (tecla `O`) e `line_fit` gravado no JSON.

### Menos trabalho manual: tecla `A`

Ela ajusta os 4 cantos da quadra (8 parâmetros) para as linhas do desenho
caírem sobre as linhas do chão. Usa `scipy.optimize.least_squares` com perda
robusta (Cauchy) e três etapas, de alcance largo a curto. As duas primeiras
etapas aceitam qualquer linha, para ter bacia de atração maior; a última exige a
mesma direção. O resultado só é aplicado se a nota melhorar, e `U` desfaz. Se o
resultado continuar ruim, o status avisa **"AINDA LONGE"** e pede para
aproximar os cantos.

## 3. Resultados

Medidos no `Jogo12_OLIMPO_vs_MANÍACOS` (LPB, 640×360). A referência
independente é a calibração do Jogo12 feita pelo João no PR #12, cujo arco de 3
pontos ele mediu em 6,72–6,82 m (o oficial é 6,75 m). Ela foi convertida para
o template `right`.

| Calibração | Encaixe nas linhas | Nitidez | Veredito |
|---|---|---|---|
| Manual (4 pontos, Marco) | 45 cm | 1,1× | REVISAR |
| Manual + tecla `A` | **14 cm** | 3,7× | BOM |
| João (PR #12) | 16 cm | 3,2× | BOM |

- **A calibração do `A` fica a 4,6 cm da do João** (mediana sobre a quadra;
  p90 de 13 cm; máximo de 24 cm). Ou seja, o ajuste automático chega,
  sozinho, a uma calibração validada à parte.
- Tempo: 0,4 s para o `A`; 2 ms por nota (dá para recalcular a cada arrasto).
- **Câmera sintética** (resposta conhecida): com a quadra deslocada até 1 m em
  4 direções, o `A` volta para ~1 cm.
- **Alcance do `A`** (deslocando um canto do encaixe certo, 4 cantos × 2 direções):

  | Deslocamento | Volta ao encaixe certo |
  |---|---|
  | 0,5 m | 8/8 (a até 12 cm) |
  | 1 m | 7/8 |
  | 2 m | 4/8 |
  | 3–4 m | 0/16 |

- **Textura deixou de enganar a nota.** No drone (IMG_0107, 4K), com a moldura
  ainda nas bordas da imagem e a quadra totalmente errada, a versão anterior da
  nota dava **1 cm, EXCELENTE**. A atual dá 13 cm com nitidez 0,8×, ou seja,
  **AMBIGUO**. Há um teste com um frame de textura sintética: a versão anterior
  dava 3 cm EXCELENTE nele.

Por que 14 cm e não ~1 cm, como no sintético? Parte das linhas do template não
está pintada no piso da LPB (ex.: o limite de 11 m), e as bordas da imagem têm
distorção de lente e linhas de outros esportes. A mediana inclui esses trechos.
O garrafão e a linha de fundo encaixam em verde.

### Drone (IMG_0107 e IMG_0114, 4K, `--basket-side top --ignore-bottom 0`)

Ponto de partida: a calibração antiga do drone
(`assets/homografia_outdoor_refinada.json`, 8 pontos sobre o `Background_2`),
convertida para o template em metros pelos 4 cantos da quadra.

| Vídeo | Ponto de partida | Antes do `A` | Depois do `A` |
|---|---|---|---|
| IMG_0107 | calibração antiga, convertida | 7 cm, nitidez 1,4×, AMBIGUO | **3 cm**, nitidez 1,9×, EXCELENTE |
| IMG_0114 | calibração do IMG_0107, sem nenhum clique | 5,5 cm, nitidez 1,46×, AMBIGUO | **3 cm**, nitidez 2,4×, EXCELENTE |

![Drone IMG_0107: calibração antiga (em cima) e depois do A (embaixo)](../../../guias/images/tuner/07-drone-antes-depois.jpg)

- **Na calibração antiga, o arco de 3 pontos ficava abaixo do arco pintado.**
  Depois do `A`, ele fica em cima da linha (verde).
- **Outro vídeo do mesmo local sai sem clique:** basta abrir o IMG_0114 com
  `--points-json assets/calibration/IMG_0107.json` e apertar `A`.
- Calibrações salvas pelo tuner em `assets/calibration/IMG_0107.json` e
  `assets/calibration/IMG_0114.json`.
- **Vermelho que não é erro:** nessa quadra não são pintados o semicírculo
  pequeno sob a cesta, a metade de baixo do círculo do lance livre e o trecho da
  linha de fundo sobre o garrafão. Eles ficam vermelhos mesmo com o encaixe
  certo; a mediana tolera esses trechos.
- **Nitidez mais baixa que na LPB:** 1,9–2,4× com o encaixe certo, contra 3,7×
  na LPB, porque o piso de placas tem textura que parece linha. O limite de
  1,5× ficou apertado para o drone: as calibrações de partida, que estavam
  quase certas (só um pouco fora no arco), deram 1,4× e apareceram como
  AMBIGUO. Por enquanto o limite foi mantido.
- **A câmera fica parada nos dois vídeos** (conferido em 6 frames de 0 a
  ~6,5 min), então a homografia fixa vale para o vídeo inteiro.

## 4. O que foi tentado e descartado

| Tentativa | Por que saiu |
|---|---|
| Busca global (centenas de posições iniciais) | "Encaixou" a quadra na arquibancada: bordas de degraus parecem linhas brancas. Por isso o `A` é um refinamento local. |
| Soma de quadrados simples no ajuste | Trechos sem linha pintada dominavam a soma e o ajuste quase não saía do lugar (38 → 36 cm). Trocado por perda Cauchy. |
| Otimizador Powell | Divergiu. |
| Filtro de "coerência" para cortar textura | Cortava linhas reais da LPB (cruzamentos, arcos) e piorava o `A` (20 cm). A nitidez resolveu o problema da textura sem esse custo. |
| Exigir a mesma direção em todas as etapas do `A` | Reduzia o alcance: o deslocamento de 1 m na diagonal deixou de voltar no sintético. Ficou só na etapa final. |

## 5. Testes

`uv run python -m unittest discover -s tests`: **32 testes OK** (1 pulado: depende
de um arquivo local que não está no repositório).

Testes novos: `test_reference_frame.py`, `test_tuner_template_scale.py`,
`test_line_fit.py` (nota, nitidez, textura, frame 4K, recuperação do `A`) e
`test_tuner_auto_fit.py` (mensagens do `A`, inclusive "AINDA LONGE"). Também
foram corrigidos `test_manual_halfcourt.py` (caminhos) e
`test_manual_homography_geometry.py` (pula se o arquivo local não existe).

## 6. Pendências

- [x] Medir no drone (IMG_0107 e IMG_0114): seção 3.
- [ ] Medir no Jogo15 (LPB) e testar correção de lente no drone.
- [x] Conferir se o drone se move durante o vídeo: não se move (seção 3).
- [ ] Avaliar se o limite de nitidez (1,5×) precisa ser menor para o drone.
- [ ] `scripts/eval_homography_metrics.py` ainda converte metros pelo jeito
      antigo (imagem inteira = 15 × 11 m): corrigir ou trocar pela nota de encaixe.
- [ ] Atualizar ou aposentar o guia antigo, cujos números são inválidos (seção 1).
- [ ] Comparar com a calibração do Carlos (`feature/pipeline-3x3`, DLT em
      metros) e registrar se adotamos (issue #23).
- [x] Registrar estes números na issue #20 (comentário de 22/10/2026).
- [x] Commits por assunto e push da branch.
- [ ] PR (revisão do Carlos): destino a definir com a equipe.
- [ ] Alteração local separada, fora deste assunto:
      `scripts/test_manual_homography_video.py` com um caminho padrão de pesos.

## Arquivos

| Arquivo | O que é |
|---|---|
| `scripts/homography_tuner.py` | Tuner: `--video`, templates por sentido, nota, tecla `A`, avisos |
| `src/homography/line_fit.py` | Nota de encaixe nas linhas e ajuste automático |
| `src/homography/reference_frame.py` | Frame mediano sem jogadores |
| `scripts/make_3x3_template.py` | Gera o template da meia quadra (`--basket-side`) |
| `assets/court_3x3_template*.png`, `assets/dst_homo_3x3*.json` | Templates e escala (do PR #12 + versões `right`/`left`) |
| `docs/guias/tuner-homografia.md`, `docs/guias/images/tuner/` (na raiz do repositório) | Guia de uso com prints |
| `assets/calibration/IMG_0107.json`, `assets/calibration/IMG_0114.json` | Calibrações do drone (3 cm, EXCELENTE) |
| `tests/test_*.py` | Testes listados acima |
