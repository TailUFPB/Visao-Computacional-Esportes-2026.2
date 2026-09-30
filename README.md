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