# Guia: colocar o SpotAI no ar (de graça)

Três serviços, todos no plano gratuito:

| O quê | Onde | Plano |
|---|---|---|
| Banco | Supabase | Free (500 MB, pausa após 1 semana sem acesso) |
| API (`backend/api`) | Vercel, projeto 1 | Hobby |
| Site (`frontend`) | Vercel, projeto 2 | Hobby |

Ordem: banco → API → site → publicar o primeiro jogo. Leva uns 20 minutos.
Nenhuma chave vai para o git: tudo é configurado nos painéis.

## 1. Supabase

1. Em [supabase.com](https://supabase.com), crie um projeto (região São Paulo, `sa-east-1`).
   Guarde a senha do banco num gerenciador de senhas.
2. Abra **SQL Editor → New query**, cole o conteúdo de
   `supabase/migrations/20261017000000_schema_inicial.sql` e clique em **Run**.
   (Com a CLI: `npx supabase link --project-ref <ref>` e `npx supabase db push`.)
3. Em **Project Settings → API**, anote:
   - `Project URL` → `SUPABASE_URL`
   - chave `anon` / publishable → `SUPABASE_ANON_KEY`
   - chave `service_role` / secret → `SUPABASE_SERVICE_ROLE_KEY` (**segredo**: só vai para a API)

Detalhes do schema e da segurança em [`supabase/README.md`](../../supabase/README.md).

## 2. API na Vercel

1. Em [vercel.com/new](https://vercel.com/new), importe o repositório do GitHub.
2. **Root Directory**: `backend/api`. O preset detecta FastAPI (o `main.py` expõe `app`).
3. Em **Environment Variables**, adicione:

   | Nome | Valor |
   |---|---|
   | `SUPABASE_URL` | do passo 1 |
   | `SUPABASE_ANON_KEY` | do passo 1 |
   | `SUPABASE_SERVICE_ROLE_KEY` | do passo 1 |
   | `INGEST_TOKEN` | gere com `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
   | `ALLOWED_ORIGINS` | URL do site (preencha depois do passo 3), ex.: `https://spotai.vercel.app` |

4. **Deploy**. Confira `https://<api>.vercel.app/health`: deve responder
   `{"status": "ok", "storage": "supabase", ...}`. Se mostrar `"memory"`, falta `SUPABASE_URL`.

## 3. Site na Vercel

1. Importe o **mesmo repositório** de novo, como outro projeto.
2. **Root Directory**: `frontend` (preset Next.js).
3. Variável: `SPOTAI_API_URL` = URL da API do passo 2 (sem barra no final).
4. **Deploy**. Volte à API e coloque a URL do site em `ALLOWED_ORIGINS` (redeploy da API).

Sem `SPOTAI_API_URL` o site sobe com os jogos de demonstração; útil para testar o visual antes.

## 4. Publicar o primeiro jogo

No PC com GPU, dentro de `backend/ai`:

```bash
cp .env.example .env
# SPOTAI_API_URL=https://<api>.vercel.app
# SPOTAI_INGEST_TOKEN=<o mesmo INGEST_TOKEN da API>

uv run python scripts/publish_results.py outputs/jogo/stats/results.json \
    --title "IFPB x BSL" --league "LPB 3x3" --date 2026-09-20 --team 0=IFPB --team 1=BSL --dry-run
# conferiu? rode de novo sem --dry-run
```

O jogo aparece no site em até um minuto (tempo do cache).

## Deploy automático

Com o repositório conectado, cada push na `main` publica os dois projetos; cada PR ganha uma URL de
preview. Para não reconstruir a API quando só o site muda (e vice-versa), em **Settings → Build and
Deployment → Ignored Build Step** use:

- API: `git diff HEAD^ HEAD --quiet -- .`
- Site: `git diff HEAD^ HEAD --quiet -- .`

(com o Root Directory configurado, `.` é a pasta do projeto).

## Problemas comuns

| Sintoma | Causa provável |
|---|---|
| Site mostra "Falha ao carregar" depois de dias parado | o Supabase Free pausou: **Restore project** no painel |
| `POST /v1/ingest` responde 503 | `INGEST_TOKEN` não configurado na API |
| responde 401 | token do `.env` da IA diferente do da API |
| responde 422 | `results.json` fora do contrato; a mensagem diz o campo ([contrato](../contrato-resultados.md)) |
| responde 502 | chave do Supabase errada ou migration não aplicada |
| Site não mostra o jogo novo | cache de 1 minuto; recarregue depois |
| Erro de CORS no navegador | a URL do site não está em `ALLOWED_ORIGINS` (só afeta chamadas do navegador) |
