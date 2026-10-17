# Visão Computacional Esportes 2026.2 — LPB Vision 3x3

Sistema de scouting automatizado para a Liga Paraibana de Basquete 3x3
(LPB), usando visão computacional para extrair métricas de jogadores a
partir de vídeos de transmissão. Constrói em cima do pipeline desenvolvido
na rotação anterior (CV_2026.1), adaptado para o formato 3x3 (meia quadra).

## Boas práticas de desenvolvimento

- Nunca faça commit de pesos de modelo (`*.pt`, `*.pth`), vídeos ou qualquer
  arquivo grande — eles já estão no `.gitignore`. Se precisar de algo assim
  versionado, discuta com o time antes.

- Nunca faça commit de arquivos `.env` ou de qualquer credencial/chave de
  API (ex.: chave do Roboflow). Mesmo em repositório privado, isso é risco
  de segurança.

- Antes de começar a trabalhar em algo, verifique qual branch você deve usar
  como base (normalmente `main`). Não faça commits diretamente nela.

- Nomenclatura de branches segue o padrão Git Flow, com a área do projeto no
  lugar do nome do módulo. Exemplos:
  - `feature/adaptacao-3x3/homografia-meia-quadra`
  - `feature/pipeline/teste-checkpoint-anterior`
  - `fix/deteccao/erro-tracking-oclusao`

- Prefira código limpo e fácil de entender, seguindo os princípios SOLID,
  DRY e YAGNI sempre que possível.

- Nomes de variáveis, funções, classes e arquivos devem ser escritos em
  inglês (é o padrão já usado no código herdado da rotação anterior, ex.:
  `player_in_possession`, `court_detector_step`). Comentários podem ser em
  português quando ajudar a explicar algo específico do domínio (regras do
  3x3, critérios de corte de vídeo, etc.).

- Mensagens de commit devem ser descritivas e seguir o padrão
  [Conventional Commits](https://www.conventionalcommits.org/pt-br/v1.0.0/).
  Isso facilita o time entender o que foi feito e reverter algo se precisar.

- Ao terminar uma tarefa, dê push na sua branch e abra um Pull Request,
  marcando quem deve revisar. Nenhuma branch é mergeada em `main` sem
  revisão de pelo menos uma outra pessoa.

- Se tiver dúvida sobre como implementar algo, pergunte no grupo antes de
  travar sozinho por muito tempo — principalmente considerando que boa
  parte do código é herdado de outro projeto e pode não estar óbvio de cara.

## Ambiente

- **Python 3.12**
- Gerenciador de pacotes: **uv**

Instalar o uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Instalar as dependências do projeto:
```bash
uv sync
```

Se sua máquina **não tem GPU NVIDIA**, troque o PyTorch pela versão CPU
(mais leve, evita baixar dependências CUDA desnecessárias):
```bash
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

Verificar se está tudo certo:
```bash
uv run python -c "import torch; print('CUDA disponível:', torch.cuda.is_available())"
```

## Modelos (herdados da rotação anterior — 5x5)

Os modelos usados como ponto de partida vêm do projeto da rotação passada
(CV_2026.1), que trabalhou com basquete de quadra cheia (5x5). Nosso
objetivo é avaliar o quanto esses modelos generalizam para o 3x3 e ajustar
o que for necessário (ex.: homografia, calibração de quadra).

Pesos disponíveis em:
https://drive.google.com/drive/folders/1qmdY6Vd8N2TU-Cf6S4XmHXMsv9E8jW3b?usp=sharing

Baixe os pesos e coloque exatamente nesta estrutura dentro de `models/`:

```
models/
├── detector/
│   └── rfdetr-m-basketball.pth
├── seg/
│   └── yolo26m-seg.pt
├── court_keypoint/
│   └── yolo26l-court-v1a-teste.pt
└── pose/
    └── yolo11n-pose.pt

fashionclip_trained/
└── best_model/
```

## Vídeos (nossos — 3x3)

Vídeos das transmissões da LPB já separados por partida (3x3, meia quadra):
https://drive.google.com/drive/folders/15YOSKSP0Mk9FFCk6YIpDnGTZhyWk_wnR?usp=sharing

Baixe o que for usar e salve localmente em `videos/`.

## Como rodar

Teste rápido (processa só os primeiros segundos, pra validar que o ambiente
está funcionando):
```bash
uv run python scripts/test_stats.py --video videos/nome_do_video.mp4 --max-frames 300
```

Rodar sem limite de frames (processa o vídeo completo):
```bash
uv run python scripts/test_stats.py --video videos/nome_do_video.mp4
```

### Pipeline 3x3 (câmera fixa)

No 3x3 a câmera não se mexe, então a homografia é calibrada **uma vez por
vídeo**, com pontos marcados à mão, em vez de detectar a quadra em todo
frame. O detector de quadra do 5x5 foi treinado com vistas laterais da
quadra inteira e confunde as metades na vista diagonal.

1. Calibrar: indique onde a quadra está num frame do vídeo. Escolha no
   minimapa um **ponto** (cruzamento de linhas), uma **linha** ou um **arco**
   e clique onde ele aparece no vídeo. Para linhas e arcos, dê 2 a 4 cliques
   em qualquer lugar ao longo deles. Isso resolve o caso de cantos cortados
   pelo ângulo da câmera. As linhas da quadra aparecem em amarelo por cima
   do vídeo, ao vivo, e o elemento em vermelho é o mais suspeito.
   ```bash
   uv run python scripts/calibrate_3x3_court.py --video videos/jogo.mp4
   ```
   Isso gera `assets/calibration/jogo.json` e `assets/calibration/jogo.png`.
   Mire num erro médio abaixo de ~0,3 m. Se as linhas amarelas não
   coincidirem com as da quadra, refaça a calibração.
2. Rodar o pipeline. Para testar, use um trecho curto (300 frames = 10 s):
   ```bash
   uv run python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json \
       --team-names "IFPB,BSL" --start-frame 3000 --max-frames 300
   ```
   Tire `--start-frame`/`--max-frames` para processar o jogo inteiro (~6 frames/s numa RTX 4050).

   Os times são separados pelas cores do próprio jogo, sem treino: antes de
   processar, o pipeline amostra 40 frames, pega os jogadores em quadra e os
   agrupa em "mais claro" e "mais escuro". Em `--team-names`, informe o time
   de uniforme claro primeiro. Confira o agrupamento em
   `outputs/<video>/stats/teams_check.png`.

   Só entra na análise quem está a até 11 m da linha de fundo (a profundidade
   oficial da quadra 3x3), mais uma margem de 0,5 m. Isso deixa de fora quem está
   sentado no círculo central ou aquecendo na outra metade. Ajuste com
   `--play-depth` e `--court-margin`.

   Se a arbitragem estiver sendo lida como jogador (uniforme de cor viva, por
   exemplo) e os times saírem misturados no `teams_check.png`, rode com
   `--color-groups 3`: os dois maiores grupos de cor viram os times e o
   terceiro fica sem time. Com `--referee-by-color`, quem fica sem time passa
   a contar como árbitro.

   Se o vídeo é uma colagem de trechos (saída do `remover_trechos.py`), gere a
   lista de emendas com `Corte_videos/listar_emendas.py` e passe em
   `--segments`: o rastreamento é reiniciado em cada emenda, para um ID não
   passar de uma pessoa a outra.

Para trazer um vídeo de outra liga (download, corte, calibração, execução e
avaliação contra anotação no CVAT), siga o
[guia de vídeo externo](docs/guia-video-externo.md). O teste feito com o
Campeonato Paulista 3x3 está em [docs/outras-ligas-dupla3](docs/outras-ligas-dupla3/README.md).

O modelo da meia quadra (em metros) fica em `assets/court_3x3_half.json`. O
`CourtFilterStep` descarta pessoas cujo pé cai fora da quadra: aquecimento na
outra metade, banco e torcida.
Testes:
```bash
uv run pytest
```

## Detecção de arremesso

Modelo de tentativa de arremesso (quem, quando e de onde) que alimenta o
shotmap: dataset de clipes, anotação, treino, avaliação por evento e
integração no pipeline em [docs/shooting_model.md](docs/shooting_model.md).

## Grafo do código (graphify)

O repositório vem configurado para o [graphify](https://github.com/Graphify-Labs/graphify),
que gera um grafo de conhecimento do código consultado pelo Claude Code
(ver `CLAUDE.md` e `.claude/`). O grafo fica em `graphify-out/`, que não
vai para o git: cada pessoa gera o seu.

```bash
uv tool install graphifyy      # CLI `graphify` (Python >= 3.10)
graphify update .              # gera/atualiza o grafo só com AST, sem LLM
graphify query "como o shotmap registra um arremesso?"
```

## Preparação de vídeo (corte de partidas e remoção de tempo morto)

Isso é feito num repositório separado, não neste:
https://github.com/carlimmsantos/visao-computacional-3x3 (pasta `Corte_videos/`)


## Referência

Pipeline original (rotação anterior), mantido como referência:
https://github.com/carlimmsantos/visao-computacional-3x3