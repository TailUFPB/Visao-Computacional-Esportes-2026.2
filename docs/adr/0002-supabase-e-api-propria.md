# 0002 — Supabase como banco, com escrita só pela API

**Status:** aceita (outubro de 2026)

## Contexto

O site precisa de um banco gratuito acessível de uma função serverless. Os dados são pequenos (JSON de
estatísticas), escritos raramente e lidos por qualquer visitante.

## Decisão

- Postgres do **Supabase Free**. Schema versionado em `supabase/migrations/`.
- **RLS** em todas as tabelas, com política só de `select` para leitura pública.
- Escrita por uma função `ingest_game(payload jsonb)` (`security definer`) que só a `service_role`
  executa. Ela grava o jogo inteiro numa transação e substitui o anterior com o mesmo `slug`.
- Uma **API própria** (FastAPI) fica na frente: valida o contrato com pydantic, guarda a chave
  `service_role` e exige o `INGEST_TOKEN` da IA. O site fala só com a API.
- Heatmaps vão como grades JSON, não imagens: dispensa o Storage e economiza espaço.

## Alternativas consideradas

- *Site lendo direto do Supabase com a chave anônima*: funciona, mas espalharia o formato das tabelas
  pelo front e deixaria a validação da ingestão sem dono.
- *SQLite/JSON no repositório*: grátis, mas cada jogo novo exigiria um commit e um deploy.

## Consequências

- Projetos Free pausam após uma semana sem acesso; o primeiro acesso depois disso falha até alguém
  reativar no painel (a página de erro do site explica isso). O cache do site reduz o problema.
- Limite de 500 MB de banco: suficiente para milhares de jogos neste formato.
