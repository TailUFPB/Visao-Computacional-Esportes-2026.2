# Arquitetura do SpotAI

## Visão geral

```mermaid
flowchart LR
    subgraph local["PC com GPU da equipe"]
        V[Vídeo do jogo<br/>Google Drive] --> AI["backend/ai<br/>detecção · tracking · homografia<br/>times · arremessos · estatísticas"]
        LIB["libs/homography<br/>court-homography"] -.-> AI
        AI --> R[(results.json)]
        R --> P[publish_results.py]
    end
    subgraph cloud["Nuvem (plano gratuito)"]
        API["backend/api<br/>FastAPI · Vercel"]
        DB[("Supabase<br/>Postgres + RLS")]
        WEB["frontend<br/>Next.js · Vercel"]
    end
    P -- "POST /v1/ingest<br/>Bearer token" --> API
    API -- "RPC ingest_game<br/>service_role" --> DB
    API -- "GET (anon, só leitura)" --> DB
    WEB -- "GET /v1/games…<br/>cache de minutos" --> API
    U((Visitante)) --> WEB
```

Quatro partes, cada uma com uma responsabilidade e uma forma de rodar:

| Parte | Pasta | Roda em | Linguagem | Responsabilidade |
|---|---|---|---|---|
| IA | `backend/ai` | PC com GPU, sob demanda | Python 3.12, torch | transformar vídeo em `results.json` |
| Biblioteca de homografia | `libs/homography` | importada pela IA | Python (numpy, opencv, scipy) | imagem ↔ metros na quadra; reutilizável fora do projeto |
| API | `backend/api` | Vercel (função Python) | FastAPI | validar e gravar resultados; servir os jogos |
| Banco | `supabase/` | Supabase Free | Postgres | guardar jogos, times, jogadores e arremessos |
| Site | `frontend` | Vercel (Next.js) | TypeScript, React | mostrar estatísticas, heatmaps e shotmap |

## Fluxo de um jogo novo

```mermaid
sequenceDiagram
    actor E as Equipe
    participant AI as backend/ai
    participant API as backend/api
    participant DB as Supabase
    participant W as Site
    E->>AI: calibrate_3x3_court.py (uma vez por vídeo)
    E->>AI: main_3x3.py --video jogo.mp4
    AI-->>E: outputs/jogo/stats/results.json
    E->>AI: publish_results.py --title ... --team 0=...
    AI->>API: POST /v1/ingest (Bearer INGEST_TOKEN)
    API->>API: valida o contrato (pydantic)
    API->>DB: rpc ingest_game(payload)
    DB-->>API: game_id
    W->>API: GET /v1/games/{slug} (revalida a cada minuto)
    API->>DB: select (anon)
    API-->>W: {data, error, meta}
```

## Princípios

1. **A parte pesada roda uma vez, fora da nuvem.** Inferência custa GPU; servir números não.
   O site e a API ficam no ar de graça porque só lidam com JSON pequeno.
2. **Um contrato, quatro lados.** IA, API, banco e site concordam no
   [`results.json` v1](contrato-resultados.md). Fora dele as partes não se conhecem.
3. **Ferramenta reutilizável vira biblioteca.** A homografia não depende do pipeline e tem README,
   testes e API pública próprios.
4. **Experimento não entra no caminho principal** até ter número e teste
   (`backend/ai/experiments/`).
5. **Segredo só em variável de ambiente.** A chave `service_role` do Supabase fica só na API; o site
   não tem chave nenhuma.
6. **Projetos Python independentes.** Cada um tem seu `pyproject.toml` e `uv.lock`; a API não carrega
   torch, a biblioteca não carrega o pipeline.

## Decisões registradas (ADRs)

| # | Decisão |
|---|---|
| [0001](adr/0001-ia-local.md) | IA roda localmente e publica resultados; nada de inferência na nuvem |
| [0002](adr/0002-supabase-e-api-propria.md) | Supabase como banco, com escrita só pela API |
| [0003](adr/0003-projetos-python-independentes.md) | Projetos uv independentes em vez de um workspace único |
| [0004](adr/0004-biblioteca-de-homografia.md) | Uma biblioteca canônica de homografia em `libs/homography` |

## Pesquisa que embasou a arquitetura

- Next.js para a interface e Python separado para a IA é o arranjo mais comum em 2026 para produtos
  com modelo de visão: o Next.js faz SSR/cache e o Python fica com o que precisa de torch
  ([markaicode](https://markaicode.com/vs/fastapi-vs-nextjs/)).
- Vercel + Supabase cobrem front, funções e Postgres no plano gratuito
  ([kuberns](https://kuberns.com/blogs/vercel-supabase/), [13labs](https://www.13labs.au/compare/supabase-vs-vercel)).
- Funções da Vercel não têm GPU e têm limite de tamanho (500 MB descompactado para Python), então
  torch + RF-DETR não cabem ([limites](https://vercel.com/docs/functions/limitations),
  [limite de 250 MB](https://vercel.com/kb/guide/troubleshooting-function-250mb-limit)).
- Supabase Free: 500 MB de banco e pausa após 1 semana sem acesso. Por isso só JSON vai para lá
  (heatmaps como grades, não imagens) e os vídeos ficam no Drive.
