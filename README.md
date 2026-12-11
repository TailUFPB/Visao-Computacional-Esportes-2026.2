<div align="center">

<img src="docs/assets/readme/banner.png" alt="SpotAI, o scout que assiste ao jogo: meia quadra 3x3 com uma jogada desenhada" width="100%">

# SpotAI — scouting automático de basquete 3x3

[![Site](https://img.shields.io/badge/site-spotai--theta.vercel.app-1ec8ff?style=flat-square&labelColor=1a1518)](https://spotai-theta.vercel.app)
![Quadra](https://img.shields.io/badge/quadra-FIBA%203x3%20%C2%B7%2015%C3%9711%20m-ff5d73?style=flat-square&labelColor=1a1518)
![Python](https://img.shields.io/badge/Python-3.12-eef3ff?style=flat-square&logo=python&logoColor=eef3ff&labelColor=1a1518)
![Next.js](https://img.shields.io/badge/Next.js-16-eef3ff?style=flat-square&logo=nextdotjs&logoColor=eef3ff&labelColor=1a1518)
![FastAPI](https://img.shields.io/badge/FastAPI-API-eef3ff?style=flat-square&logo=fastapi&logoColor=eef3ff&labelColor=1a1518)
![Supabase](https://img.shields.io/badge/Supabase-Postgres-eef3ff?style=flat-square&logo=supabase&logoColor=eef3ff&labelColor=1a1518)

**[Ver o site](https://spotai-theta.vercel.app)** · [Como funciona](#como-funciona-em-8-etapas) · [Começando](#começando) · [A história do projeto](docs/blog/2026-12-do-5x5-ao-3x3.md)

</div>

---

Projeto da **Diretoria de Visão Computacional da TAIL (UFPB)**, rotação 2026.2, para a
**Liga Paraibana de Basquete 3x3 (LPB)**.

O SpotAI assiste ao vídeo de uma partida e devolve as estatísticas de cada jogador, sem ninguém anotar
nada à mão: distância percorrida, velocidade média e máxima, área de movimentação, tempo em quadra,
mapas de calor e o mapa de arremessos. Tudo aparece num site público, de graça.

```
vídeo da partida ──► IA (PC com GPU) ──► results.json ──► API ──► Supabase ──► site
```

<p align="center">
  <img src="docs/assets/readme/site-home.jpg" alt="Home do site do SpotAI com um trecho de jogo da LPB e os seis jogadores detectados" width="100%">
  <br>
  <sub>Seis segundos de um jogo da LPB no site: os seis jogadores rastreados, numerados e com a cor do time. A meia quadra em azul é a que a homografia encontra no piso.</sub>
</p>

## O que o SpotAI mede

O que um técnico de 3x3 quer saber, tirado só do vídeo:

| Pergunta do técnico | Medida no SpotAI | Unidade |
|---|---|---|
| Quem carregou o time? | distância percorrida | m |
| Quem tem explosão? | velocidade máxima e média | km/h |
| Quem cobre mais quadra? | área de movimentação | m² |
| Quanto tempo cada um jogou? | tempo em quadra | min, s |
| Onde cada um gosta de jogar? | mapa de calor por jogador e por time | garrafão, meia distância, fora do arco |
| De onde arremessa e se cai? | mapa e linha do tempo de arremessos, com cesta ou erro | posição na quadra |

Na página de cada jogador, essas medidas viram uma ficha com atributos de 0 a 99 (velocidade,
intensidade, resistência, cobertura, ataque e precisão) e um estilo de jogo, para comparar atletas de
partidas diferentes.

## Como funciona, em 8 etapas

| # | Etapa | Como |
|---|---|---|
| 1 | **Vídeo** | câmera fixa em diagonal cobrindo a meia quadra |
| 2 | **Calibração** | pontos, linhas e arcos da quadra FIBA 3x3 clicados uma vez por vídeo |
| 3 | **Detecção e tracking** | RF-DETR encontra jogadores; BoT-SORT mantém o mesmo ID entre quadros |
| 4 | **Homografia** | o pé de cada jogador vira uma posição em metros na quadra |
| 5 | **Filtro de quadra** | banco, torcida e aquecimento na outra metade ficam de fora |
| 6 | **Times** | as cores dos uniformes do próprio jogo separam claros e escuros, sem treino |
| 7 | **Arremessos** | pose (YOLO-pose) + classificador detectam cada tentativa |
| 8 | **Estatísticas** | métricas por jogador e por time, heatmaps e shotmap |

A **homografia** é o coração do projeto: como o piso da quadra é um plano, uma matriz 3×3 liga a
imagem da câmera à vista de cima, em metros reais. Ela virou uma biblioteca própria, reutilizável em
qualquer esporte de quadra: [`libs/homography`](libs/homography/README.md).

<p align="center">
  <img src="docs/assets/readme/site-homografia.png" alt="Demonstração da homografia no site: o jogador arrastado na imagem da câmera aparece na quadra vista de cima, em metros" width="100%">
  <br>
  <sub>No site dá para arrastar o jogador na imagem da câmera e ver onde ele cai na quadra, em metros: distância da lateral, da linha de fundo e da cesta.</sub>
</p>

## No site

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/assets/readme/site-jogo.png" alt="Página de um jogo: metros corridos por time, arremessos no tempo, mapa de calor e tabela de jogadores"></td>
    <td width="50%" valign="top"><img src="docs/assets/readme/site-jogador.png" alt="Página de um jogador: ficha com atributos, radar, números da partida, mapa de calor e mapa de arremessos"></td>
  </tr>
  <tr>
    <td valign="top"><sub><b>Jogo.</b> Metros corridos por time, cada arremesso no tempo (cesta ou erro), mapa de calor e a tabela dos jogadores.</sub></td>
    <td valign="top"><sub><b>Jogador.</b> Ficha com atributos e estilo de jogo, os números da partida, onde passou mais tempo e de onde arremessou.</sub></td>
  </tr>
</table>

## Arquitetura

```mermaid
flowchart LR
    subgraph local["PC com GPU da equipe"]
        V[Vídeo<br/>Google Drive] --> AI["backend/ai<br/>pipeline de visão"]
        LIB["libs/homography"] -.-> AI
        AI --> R[(results.json)]
    end
    subgraph cloud["Nuvem — plano gratuito"]
        API["backend/api<br/>FastAPI na Vercel"]
        DB[("Supabase<br/>Postgres")]
        WEB["frontend<br/>Next.js na Vercel"]
    end
    R -- "POST /v1/ingest (token)" --> API
    API <--> DB
    WEB -- "GET /v1/games" --> API
```

- **A IA roda local.** Torch e os modelos não cabem numa função serverless e não existe GPU gratuita na
  nuvem; um jogo é processado uma vez e lido muitas. ([ADR 0001](docs/adr/0001-ia-local.md))
- **A API é leve** (FastAPI, sem torch): valida o resultado, grava no Supabase e serve o site.
- **O banco só aceita escrita da API** (RLS + função `ingest_game` restrita à `service_role`).
- **O site só lê**, com cache de minutos; sem API configurada, mostra jogos de demonstração.
- As partes conversam por um único formato: o [contrato `results.json`](docs/contrato-resultados.md).

Detalhes, diagramas de sequência e decisões em [`docs/architecture.md`](docs/architecture.md).

## Mapa do repositório

```
frontend/              site (Next.js 16, React 19, Tailwind 4)          → Vercel
backend/
  api/                 API FastAPI: leitura dos jogos e ingestão         → Vercel (Python)
  ai/                  pipeline de visão computacional (torch, RF-DETR)  → PC com GPU
    main_3x3.py        ponto de entrada do pipeline
    src/               etapas do pipeline
    scripts/           calibração, avaliação, dataset, publicação (índice no README)
    experiments/       pesquisa isolada (tracking v2, Re-ID, task 4)
libs/
  homography/          biblioteca court-homography (reutilizável)
supabase/              schema SQL, RLS e função de ingestão
docs/
  architecture.md      arquitetura e princípios
  adr/                 decisões registradas
  contrato-resultados.md
  guias/               deploy, calibração, vídeo de outra liga
  modelos/             modelo de arremesso
  relatorios/          relatórios de cada dupla
```

Cada pasta de primeiro nível tem um README próprio.

## Começando

Pré-requisitos: [uv](https://docs.astral.sh/uv/) (instala o Python 3.12 sozinho), Node.js 20+ e Git.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                  # macOS/Linux
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Site (2 minutos, sem nada mais)

```bash
cd frontend && npm install && npm run dev        # http://localhost:3000, dados de demonstração
```

### API

```bash
cd backend/api && uv sync && uv run uvicorn main:app --reload      # http://localhost:8000/docs
# no frontend: SPOTAI_API_URL=http://localhost:8000 em .env.local
```

### IA

```bash
cd backend/ai && uv sync              # baixa torch com CUDA; sem GPU veja backend/ai/README.md
# pesos em backend/ai/models/ e vídeos em backend/ai/videos/ (links do Drive no README da IA)
uv run python scripts/calibrate_3x3_court.py --video videos/jogo.mp4
uv run python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json --max-frames 300
```

### Testes

```bash
(cd libs/homography && uv run pytest)
(cd backend/api && uv run pytest)
(cd backend/ai && uv run pytest)
(cd frontend && npm run lint && npm run build)
```

## Do vídeo novo ao site

1. Baixe o vídeo do [Drive de vídeos](https://drive.google.com/drive/folders/15YOSKSP0Mk9FFCk6YIpDnGTZhyWk_wnR?usp=sharing)
   para `backend/ai/videos/`. Se for uma transmissão com replays, prepare antes
   ([guia de vídeo externo](docs/guias/video-externo.md)).
2. Calibre a quadra (`scripts/calibrate_3x3_court.py`); mire em erro médio abaixo de 0,3 m.
3. Rode `main_3x3.py` e confira `outputs/<video>/stats/teams_check.png`.
4. Publique: `scripts/publish_results.py outputs/<video>/stats/results.json --title ... --team 0=... --team 1=... --to-site`.
   Isso grava o jogo em `frontend/src/data/games/`.
5. Faça commit desses arquivos numa branch, abra o PR e faça o merge na `main`: o site
   é publicado sozinho em cerca de um minuto (`.github/workflows/deploy-site.yml`).

Colocar o site no ar pela primeira vez: [guia de deploy](docs/guias/deploy.md).

## Tecnologias e custo

| Parte | Tecnologia | Hospedagem | Custo |
|---|---|---|---|
| Site | Next.js 16, React 19, TypeScript, Tailwind CSS 4 | Vercel Hobby | R$ 0 |
| API | FastAPI, pydantic, httpx | Vercel Hobby (função Python) | R$ 0 |
| Banco | Postgres com RLS | Supabase Free (500 MB) | R$ 0 |
| IA | PyTorch, RF-DETR, YOLO (pose e segmentação), BoT-SORT, scikit-learn | PC da equipe | R$ 0 |
| Homografia | numpy, OpenCV, SciPy | biblioteca | R$ 0 |
| Vídeos e pesos | — | Google Drive | R$ 0 |

Limites que importam: o Supabase Free pausa após uma semana sem acesso (reative no painel), e funções da
Vercel não têm GPU (por isso a IA é local).

## Como contribuir

- **Branch**: nunca commite direto na `main`. Use Git Flow com a área do projeto:
  `feature/site/pagina-jogador`, `feature/homografia/arco-lateral`, `fix/api/cors`.
- **Commits**: [Conventional Commits](https://www.conventionalcommits.org/pt-br/v1.0.0/) em português:
  `feat(homografia): ...`, `fix(site): ...`, `docs: ...`, `test: ...`.
- **PR**: abra um Pull Request e peça revisão de pelo menos uma pessoa. Nada entra na `main` sem revisão.
- **Código** em inglês (nomes de variáveis, funções, arquivos), como no código herdado; comentários e
  documentação podem ser em português.
- **Nunca commite** pesos (`*.pt`, `*.pth`), vídeos, `outputs/`, `.env` ou chaves de API (Roboflow,
  Supabase, CVAT). Use os `.env.example` como modelo.
- **Experimento** vai em `backend/ai/experiments/` com README; só entra no pipeline com teste e número.
- **Mudou o `results.json`?** Atualize os quatro lados listados no [contrato](docs/contrato-resultados.md).
- **Dúvida?** Pergunte no grupo antes de travar sozinho: boa parte do código é herdada da rotação 2026.1.

### Grafo do código (graphify)

O repositório está configurado para o [graphify](https://github.com/Graphify-Labs/graphify), que gera
um grafo de conhecimento do código usado pelo Claude Code (ver `CLAUDE.md`). O grafo fica em
`graphify-out/`, fora do git.

```bash
uv tool install graphifyy
graphify update .
graphify query "como o shotmap registra um arremesso?"
```

## Equipe

Diretoria de Visão Computacional da TAIL (UFPB), rotação 2026.2:

Carlos Vitor · João Vitor Chaves · João Vitor Sampaio · Marco Filho · Pedro Veloso · Sarah Calixto ·
Thiago Lorhan

Escalada como no site:

<table align="center">
  <tr>
    <td align="center" width="120"><img src="frontend/public/equipe/thiago.png" width="80" alt=""><br><b>#1 Thiago Lorhan</b><br><sub>Armador</sub></td>
    <td align="center" width="120"><img src="frontend/public/equipe/joao-chaves.png" width="80" alt=""><br><b>#2 João Vitor Chaves</b><br><sub>Ala</sub></td>
    <td align="center" width="120"><img src="frontend/public/equipe/joao-sampaio.png" width="80" alt=""><br><b>#3 João Vitor Sampaio</b><br><sub>Ala</sub></td>
    <td align="center" width="120"><img src="frontend/public/equipe/marco.png" width="80" alt=""><br><b>#4 Marco Filho</b><br><sub>Pivô</sub></td>
    <td align="center" width="120"><img src="frontend/public/equipe/pedro.png" width="80" alt=""><br><b>#5 Pedro Veloso</b><br><sub>Pivô</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="frontend/public/equipe/carlos.png" width="80" alt=""><br><b>Carlos Vitor</b><br><sub>Banco</sub></td>
    <td align="center"><img src="frontend/public/equipe/sarah.png" width="80" alt=""><br><b>Sarah Calixto</b><br><sub>Banco</sub></td>
    <td colspan="3"></td>
  </tr>
</table>

O trabalho de cada dupla está em [`docs/relatorios/`](docs/relatorios/README.md). O pipeline parte do
projeto da rotação anterior (CV_2026.1, basquete 5x5), adaptado para o 3x3.

## Pesquisa e referências

- Arquitetura Next.js + backend Python para produtos de IA:
  [FastAPI vs Next.js](https://markaicode.com/vs/fastapi-vs-nextjs/)
- Vercel + Supabase no plano gratuito:
  [kuberns](https://kuberns.com/blogs/vercel-supabase/),
  [Supabase vs Vercel](https://www.13labs.au/compare/supabase-vs-vercel)
- Limites das funções da Vercel (sem GPU, tamanho do pacote):
  [documentação](https://vercel.com/docs/functions/limitations),
  [limite de tamanho](https://vercel.com/kb/guide/troubleshooting-function-250mb-limit)
- Regras e medidas da quadra: FIBA 3x3 Official Basketball Rules
- Homografia: Hartley e Zisserman, *Multiple View Geometry in Computer Vision* (DLT normalizado)
