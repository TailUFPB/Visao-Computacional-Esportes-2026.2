# backend/api — API do SpotAI

FastAPI leve que fica entre a IA, o banco e o site:

- **lê** os jogos do Supabase e entrega ao site (`GET`, público, com cache na CDN);
- **recebe** o `results.json` que a IA publica (`POST /v1/ingest`, protegido por token).

Não tem torch nem modelo nenhum: as dependências são só `fastapi`, `pydantic` e `httpx`, por isso cabe
numa função Python gratuita da Vercel.

## Rodar localmente

```bash
cd backend/api
uv sync
uv run uvicorn main:app --reload           # http://localhost:8000/docs
```

Sem `.env` a API usa os jogos de exemplo de `sample_data/` em memória e a ingestão fica desligada.
Para falar com o Supabase e aceitar ingestão:

```bash
cp .env.example .env                       # preencha SUPABASE_* e INGEST_TOKEN
uv run uvicorn main:app --reload --env-file .env
```

Testes (sem rede, com repositório em memória):

```bash
uv run pytest
```

## Rotas

Toda resposta usa o mesmo envelope: `{"data": ..., "error": null | "mensagem", "meta": {...} | null}`.

| Método | Rota | Resposta |
|---|---|---|
| `GET` | `/health` | situação e versão; diz se está usando Supabase ou dados de exemplo |
| `GET` | `/v1/games` | lista de jogos (resumo, sem jogadores) |
| `GET` | `/v1/games/{slug}` | jogo completo: times, jogadores, arremessos e heatmaps |
| `GET` | `/v1/games/{slug}/players/{track_id}` | um jogador com o time e os arremessos dele |
| `POST` | `/v1/ingest` | grava (ou substitui) um jogo. Header `Authorization: Bearer <INGEST_TOKEN>` |

Documentação interativa (OpenAPI) em `/docs`.

Códigos de erro: `404` jogo/jogador inexistente, `401` token errado, `422` JSON fora do contrato,
`503` ingestão sem `INGEST_TOKEN` configurado, `502` falha no Supabase.

Exemplo de ingestão manual (normalmente feita por `backend/ai/scripts/publish_results.py`):

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Authorization: Bearer $INGEST_TOKEN" -H "Content-Type: application/json" \
  --data @sample_data/demo-azul-vs-branco.json
```

## Estrutura

```
main.py                 entrada da Vercel e do uvicorn (app = create_app())
spotai_api/
  app.py                rotas, CORS, envelope de erro, cabeçalho de cache
  schemas.py            modelos pydantic: o contrato results.json v1 e as respostas
  repository.py         GameRepository (interface), MemoryRepository, SupabaseRepository
  config.py             variáveis de ambiente
sample_data/            jogos sintéticos usados sem Supabase e nos testes
scripts/make_demo_data.py   gera sample_data/ e frontend/src/data/demo/
tests/                  pytest
```

### Como a escrita é protegida

1. Só a API conhece a `SUPABASE_SERVICE_ROLE_KEY` (variável de ambiente, nunca no git nem no site).
2. A ingestão grava pelo RPC `ingest_game`, que o banco só deixa a `service_role` executar.
3. A leitura usa a chave anônima; o RLS do Supabase libera só `select`.
4. O token de ingestão é comparado em tempo constante (`hmac.compare_digest`).

O banco está descrito em [`supabase/README.md`](../../supabase/README.md) e o formato do JSON em
[`docs/contrato-resultados.md`](../../docs/contrato-resultados.md).

## Variáveis de ambiente

| Variável | Obrigatória | Para quê |
|---|---|---|
| `SUPABASE_URL` | para usar o banco | URL do projeto. Vazia = `sample_data/` em memória |
| `SUPABASE_ANON_KEY` | com o banco | leituras |
| `SUPABASE_SERVICE_ROLE_KEY` | para ingestão | escrita via RPC (segredo) |
| `INGEST_TOKEN` | para ingestão | token que a IA envia; sem ele `POST /v1/ingest` responde 503 |
| `ALLOWED_ORIGINS` | não | origens do CORS, separadas por vírgula |
| `SPOTAI_DATA_DIR` | não | pasta alternativa de JSONs para o modo sem banco |

## Deploy na Vercel

Projeto separado com **Root Directory = `backend/api`**. A Vercel detecta o FastAPI pelo `main.py`
(que expõe `app`) e instala as dependências do `pyproject.toml`/`uv.lock`. Configure as variáveis acima em
Settings → Environment Variables. Passo a passo em [`docs/guias/deploy.md`](../../docs/guias/deploy.md).
