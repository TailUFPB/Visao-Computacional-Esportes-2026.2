# Validação do pipeline herdado (CV_2026.1) — Dupla 3

Issue #7. Teste do pipeline da rotação anterior (basquete 5x5, quadra
cheia) sobre um jogo 3x3 já limpo pela própria dupla.

- **Data:** 08/09/2026
- **Máquina:** macOS 15 (Apple Silicon), CPU/MPS, sem GPU NVIDIA
- **Vídeo:** `Jogo1_GUARANI_vs_MANIACAS` (versão limpa pela dupla, 1280x720, 30 fps)
- **Frames processados:** 300 (10 segundos), conforme o teste rápido da issue

## Resumo

O detector de jogadores funciona bem. A calibração de quadra **não funciona
de jeito nenhum**: zero keypoints em 300 de 300 frames, com os dois modelos
disponíveis. Como a homografia depende dos keypoints, e as estatísticas
dependem da homografia, nenhuma estatística foi produzida. Nenhum CSV,
nenhum heatmap.

Antes disso, o comando documentado no README não roda: são três defeitos de
ambiente que precisam ser corrigidos para qualquer pessoa reproduzir o teste.

| Etapa | Status |
|---|---|
| Instalação do ambiente | quebra, falta dependência |
| Comando do README | quebra, erro de import |
| Detecção de jogador | funciona |
| Tracking (BoTSORT) | funciona, IDs atribuídos |
| Detecção de quadra | **falha total, 0 keypoints** |
| Homografia | **0% dos frames** |
| Estatísticas / heatmap | não produzidos |

## O que quebrou

### 1. Dependência `trackers` ausente do `pyproject.toml`

`src/detectors/players/rfdetr_detector.py` importa `from trackers import
BoTSORTTracker`, mas `trackers` não está nas dependências. Um `uv sync`
limpo **desinstala** o pacote:

```
Uninstalled 1 package
 - trackers==2.6.0
```

E o script morre com `ModuleNotFoundError: No module named 'trackers'`.

**Correção:** adicionar `trackers==2.6.0` às dependências do `pyproject.toml`.

### 2. O comando do README não encontra o pacote `src`

O README manda rodar `uv run python scripts/test_stats.py`, mas o script
está em `scripts/` e importa `src.*`. A raiz do repositório não entra no
`sys.path`:

```
ModuleNotFoundError: No module named 'src'
```

**Contorno:** prefixar com `PYTHONPATH=.`.
**Correção:** declarar o pacote no `pyproject.toml` ou inserir a raiz no
`sys.path` no topo do script.

### 3. Caminho padrão dos pesos do detector está errado

`scripts/test_stats.py` usa `models/rfdetr-m-basketball.pth`, mas o arquivo
que o README manda baixar fica em `models/detector/rfdetr-m-basketball.pth`.
Sem passar `--detector-weights`, o script aborta.

### 4. Detecção de quadra: zero keypoints em todos os frames

Este é o bloqueio real. Testamos os dois modelos disponíveis:

| Modelo | Keypoints | Homografia OK | Velocidade |
|---|---|---|---|
| `yolo26m-court-v8a.pt` (default do script) | 0 em 300 frames | 0% | 1,9 fps |
| `yolo26l-court-v1a-teste.pt` (o do README) | 0 em 300 frames | 0% | 2,5 fps |

O diagnóstico é idêntico em todos os frames:

```
[DIAG] keypoints=0  matched_pairs=0  need>=4  H=NONE
```

A homografia exige no mínimo 4 pares de pontos e recebe zero. O
`PlayerHeatmapTracker` chega a calibrar a escala (10,71 px/m para uma quadra
de 28 m), mas nunca recebe posição de mundo, então o relatório final sai com
"Nenhuma estatística foi registrada".

**Causa provável:** os modelos foram treinados em quadra cheia de 5x5. O 3x3
é meia quadra, com marcação diferente, câmera mais baixa e enquadramento
lateral. É exatamente a hipótese que a issue queria testar, e ela se
confirma: **não generaliza**.

### 5. O detector acha todo mundo, não só quem está em quadra

Amostra de 3 frames, 69 detecções:

| Classe | Ocorrências |
|---|---|
| `player` | 52 |
| `number` | 12 |
| `referee` | 3 |
| `ball` | 2 |

São cerca de 17 a 20 "player" por frame, num jogo 3x3 que tem 6 em quadra.
O excedente é banco de reservas, comissão técnica e público na
arquibancada, todos com caixa de alta confiança. A confiança média foi de
0,749, então não é ruído de detecção: o modelo está certo, o recorte é que
falta.

Nas imagens abaixo dá para ver o problema com clareza.

![Detecções no frame 1431](deteccoes-frame-1431.jpg)

![Detecções no frame 5008](deteccoes-frame-5008.jpg)

**Sugestão:** aplicar uma máscara de região de interesse com o polígono da
quadra e descartar detecções fora dela. Já existe um `_roi.py` solto na raiz
do repositório que extrai a quadra por mediana de frames; vale formalizar.

### 6. A classe `referee` não é confiável

No frame 5008, o árbitro real (camisa preta, ao centro) sai marcado como
`player`, enquanto um espectador na arquibancada é marcado como `referee`.
Separar time por cor de uniforme vai herdar esse erro.

### 7. Desempenho: cerca de 2 fps

300 frames levaram de 122 s a 160 s nesta máquina, sem GPU NVIDIA. Nessa
taxa, um jogo limpo de 8 minutos levaria por volta de 2 horas. Para
processar as 10 partidas da dupla vai ser preciso GPU ou amostragem de
frames.

### 8. Aviso de conflito de bibliotecas

`cv2` e `av` embarcam versões diferentes de `libavdevice`, o que gera aviso
do objc na inicialização. Não impediu a execução, mas é ruído em todo log.

## O que funcionou

- **Detecção de pessoas**: precisa e estável, confiança média de 0,749.
- **Tracking BoTSORT**: roda sem erro e atribui IDs.
- **Leitura do vídeo**: o MP4 gerado pelo nosso corte abre sem problema, com
  metadados corretos (14310 frames, 30 fps).
- **As 10 classes do detector** cobrem o que interessa para o projeto:
  `ball`, `ball-in-basket`, `number`, `player`, `player-in-possession`,
  `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `referee`,
  `rim`.

## Como reproduzir

```sh
uv sync
uv pip install "trackers==2.6.0"          # enquanto o pyproject não é corrigido

PYTHONPATH=. uv run python scripts/test_stats.py \
    --video videos/Jogo1_GUARANI_vs_MANIACAS_bola_em_jogo.mp4 \
    --detector-weights models/detector/rfdetr-m-basketball.pth \
    --court-weights models/court_keypoint/yolo26m-court-v8a.pt \
    --max-frames 300 \
    --no-display
```

`--no-display` evita abrir a janela do OpenCV.

## Prioridades sugeridas

1. **Modelo de keypoints de quadra para 3x3.** É o que bloqueia estatística,
   heatmap e homografia. Sem isso o resto do pipeline não entrega nada.
   Precisa de anotação de meia quadra 3x3 e novo treino ou fine-tune.
2. **Corrigir o ambiente** (itens 1 a 3). São três linhas e destravam
   qualquer pessoa do grupo.
3. **Recorte por região de quadra** para eliminar banco e arquibancada.
4. **Rever a classe `referee`** antes de usá-la para classificar time.

## Observações do vídeo (issue #4, passo 3)

- **Uniformes:** GUARANI de vermelho e preto, MANÍACAS de roxo e preto. O
  contraste entre os dois é bom.
- **Overlay:** placar fixo da LPB na base do quadro, logo 3x3 no canto
  inferior esquerdo e logo LPB no canto inferior direito. O placar ocupa
  faixa central e pode atrapalhar detecção de quem estiver rente à borda
  inferior.
- **Quadras simultâneas:** apenas uma quadra no enquadramento.
- **Câmera:** fixa, lateral e alta, cobrindo a meia quadra inteira.
- **Público e banco:** visíveis e dentro do quadro durante todo o jogo, o
  que é a origem do excesso de detecções.
