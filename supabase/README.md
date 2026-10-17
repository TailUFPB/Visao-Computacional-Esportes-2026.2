# supabase/

Banco de dados do SpotAI (Postgres gerenciado pelo [Supabase](https://supabase.com), plano gratuito).

```
migrations/20261017000000_schema_inicial.sql   tabelas, RLS e a função ingest_game()
```

## Modelo de dados

```mermaid
erDiagram
    games ||--o{ teams : tem
    games ||--o{ players : tem
    games ||--o{ shots : tem
    games ||--o{ pipeline_runs : "foi processado por"
    teams ||--o{ players : agrupa
    players ||--o{ shots : arremessa

    games { uuid id text slug text title text league date played_at text video_url jsonb heatmap }
    teams { text key text name text color numeric distance_m }
    players { int track_id text label numeric distance_m numeric max_speed_kmh numeric area_m2 jsonb heatmap }
    shots { int frame numeric x_m numeric y_m text result }
    pipeline_runs { text pipeline_version jsonb params }
```

- **Coordenadas sempre em metros** no sistema da quadra (`x` ao longo da linha
  de fundo, `y` a partir dela) — o mesmo da biblioteca `libs/homography`.
- **Heatmaps** são grades numéricas (`{"cell_m": 0.5, "grid": [[...]]}`) e não
  imagens: ocupam poucos KB e o site desenha com as cores do tema.
  Por isso o projeto não precisa do Storage (1 GB no plano grátis).
- Vídeos **não** vão para o Supabase; ficam no Google Drive e o jogo guarda só o link.

## Segurança

| Quem | Pode |
|---|---|
| Visitante do site (chave `anon`) | `select` em todas as tabelas (RLS `leitura publica`) |
| API (`service_role`, só no servidor) | chamar `ingest_game(payload)`, que grava o jogo inteiro numa transação |

A `service_role` **nunca** vai para o front-end nem para o git. Ela fica só nas
variáveis de ambiente do projeto `backend/api` na Vercel.

## Como aplicar

**Pelo painel (mais simples):** crie um projeto em supabase.com → *SQL Editor* →
cole o conteúdo de `migrations/20261017000000_schema_inicial.sql` → *Run*.

**Pela CLI:**

```bash
npx supabase login
npx supabase link --project-ref <ref-do-projeto>
npx supabase db push
```

## Limites do plano gratuito (o que importa aqui)

- 500 MB de banco — um jogo processado ocupa ~0,5–2 MB (heatmaps inclusos).
- Projetos gratuitos **pausam após 1 semana sem acesso**; basta abrir o painel para reativar.
