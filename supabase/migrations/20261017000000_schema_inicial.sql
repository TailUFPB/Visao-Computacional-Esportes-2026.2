-- SpotAI — schema inicial
-- Tabelas com o resultado do pipeline de IA por jogo. Leitura pública (site),
-- escrita só pela API com a service role (que ignora RLS) via ingest_game().

create extension if not exists "pgcrypto";

-- ---------------------------------------------------------------------------
-- Jogos
-- ---------------------------------------------------------------------------
create table public.games (
    id              uuid primary key default gen_random_uuid(),
    slug            text not null unique check (slug ~ '^[a-z0-9][a-z0-9-]{1,80}$'),
    title           text not null,
    league          text,
    played_at       date,
    video_url       text,
    court_template  text not null default 'fiba',
    court_width_m   numeric(5, 2) not null,
    court_length_m  numeric(5, 2) not null,
    fps             numeric(6, 2),
    duration_s      numeric(10, 2),
    heatmap         jsonb,            -- {"cell_m": 0.5, "grid": [[...]]} de todos os jogadores
    created_at      timestamptz not null default now(),
    updated_at      timestamptz not null default now()
);

create table public.teams (
    id          uuid primary key default gen_random_uuid(),
    game_id     uuid not null references public.games (id) on delete cascade,
    key         text not null,       -- id do time no pipeline ("0", "1")
    name        text not null,
    color       text,                -- cor de exibição (#rrggbb)
    distance_m  numeric(10, 2) not null default 0,
    heatmap     jsonb,
    unique (game_id, key)
);

create table public.players (
    id             uuid primary key default gen_random_uuid(),
    game_id        uuid not null references public.games (id) on delete cascade,
    team_id        uuid references public.teams (id) on delete set null,
    track_id       integer not null,
    label          text,             -- nome do atleta, quando alguém identificar o ID
    distance_m     numeric(10, 2) not null default 0,
    avg_speed_kmh  numeric(6, 2) not null default 0,
    max_speed_kmh  numeric(6, 2) not null default 0,
    area_m2        numeric(8, 2) not null default 0,
    active_time_s  numeric(10, 2) not null default 0,
    frames         integer not null default 0,
    heatmap        jsonb,
    unique (game_id, track_id)
);

create table public.shots (
    id        uuid primary key default gen_random_uuid(),
    game_id   uuid not null references public.games (id) on delete cascade,
    player_id uuid references public.players (id) on delete set null,
    track_id  integer,
    frame     integer not null,
    x_m       numeric(6, 2) not null,
    y_m       numeric(6, 2) not null,
    result    text check (result in ('make', 'miss'))
);

create table public.pipeline_runs (
    id                uuid primary key default gen_random_uuid(),
    game_id           uuid not null references public.games (id) on delete cascade,
    pipeline_version  text,
    params            jsonb not null default '{}'::jsonb,
    processed_at      timestamptz not null default now()
);

create index teams_game_idx on public.teams (game_id);
create index players_game_idx on public.players (game_id);
create index players_team_idx on public.players (team_id);
create index shots_game_idx on public.shots (game_id);
create index runs_game_idx on public.pipeline_runs (game_id, processed_at desc);

-- ---------------------------------------------------------------------------
-- RLS: qualquer visitante lê; ninguém escreve pela chave anônima
-- ---------------------------------------------------------------------------
alter table public.games         enable row level security;
alter table public.teams         enable row level security;
alter table public.players       enable row level security;
alter table public.shots         enable row level security;
alter table public.pipeline_runs enable row level security;

create policy "leitura publica" on public.games         for select using (true);
create policy "leitura publica" on public.teams         for select using (true);
create policy "leitura publica" on public.players       for select using (true);
create policy "leitura publica" on public.shots         for select using (true);
create policy "leitura publica" on public.pipeline_runs for select using (true);

-- ---------------------------------------------------------------------------
-- ingest_game: grava (ou substitui) um jogo inteiro numa transação só.
-- payload = results.json do pipeline (schema_version 1) + metadados do jogo.
-- ---------------------------------------------------------------------------
create or replace function public.ingest_game(payload jsonb)
returns uuid
language plpgsql
security definer
set search_path = public
as $$
declare
    g        jsonb := payload -> 'game';
    v_game   uuid;
    v_team   jsonb;
    v_player jsonb;
    v_shot   jsonb;
begin
    if (payload ->> 'schema_version')::int is distinct from 1 then
        raise exception 'schema_version nao suportado: %', payload ->> 'schema_version';
    end if;

    insert into games (slug, title, league, played_at, video_url, court_template,
                       court_width_m, court_length_m, fps, duration_s, heatmap)
    values (g ->> 'slug', g ->> 'title', g ->> 'league', (g ->> 'played_at')::date, g ->> 'video_url',
            coalesce(g ->> 'court_template', 'fiba'), (g ->> 'court_width_m')::numeric,
            (g ->> 'court_length_m')::numeric, (g ->> 'fps')::numeric, (g ->> 'duration_s')::numeric,
            payload -> 'heatmap')
    on conflict (slug) do update set
        title = excluded.title, league = excluded.league, played_at = excluded.played_at,
        video_url = excluded.video_url, court_template = excluded.court_template,
        court_width_m = excluded.court_width_m, court_length_m = excluded.court_length_m,
        fps = excluded.fps, duration_s = excluded.duration_s, heatmap = excluded.heatmap,
        updated_at = now()
    returning id into v_game;

    -- reprocessar um jogo substitui tudo o que veio do pipeline antes
    delete from shots   where game_id = v_game;
    delete from players where game_id = v_game;
    delete from teams   where game_id = v_game;

    for v_team in select * from jsonb_array_elements(coalesce(payload -> 'teams', '[]'::jsonb)) loop
        insert into teams (game_id, key, name, color, distance_m, heatmap)
        values (v_game, v_team ->> 'key', v_team ->> 'name', v_team ->> 'color',
                coalesce((v_team ->> 'distance_m')::numeric, 0), v_team -> 'heatmap');
    end loop;

    for v_player in select * from jsonb_array_elements(coalesce(payload -> 'players', '[]'::jsonb)) loop
        insert into players (game_id, team_id, track_id, label, distance_m, avg_speed_kmh, max_speed_kmh,
                             area_m2, active_time_s, frames, heatmap)
        values (v_game,
                (select id from teams t where t.game_id = v_game and t.key = v_player ->> 'team_key'),
                (v_player ->> 'track_id')::int, v_player ->> 'label',
                (v_player ->> 'distance_m')::numeric, (v_player ->> 'avg_speed_kmh')::numeric,
                (v_player ->> 'max_speed_kmh')::numeric, (v_player ->> 'area_m2')::numeric,
                (v_player ->> 'active_time_s')::numeric, (v_player ->> 'frames')::int,
                v_player -> 'heatmap');
    end loop;

    for v_shot in select * from jsonb_array_elements(coalesce(payload -> 'shots', '[]'::jsonb)) loop
        insert into shots (game_id, player_id, track_id, frame, x_m, y_m, result)
        values (v_game,
                (select id from players p where p.game_id = v_game and p.track_id = (v_shot ->> 'track_id')::int),
                (v_shot ->> 'track_id')::int, (v_shot ->> 'frame')::int,
                (v_shot ->> 'x_m')::numeric, (v_shot ->> 'y_m')::numeric, v_shot ->> 'result');
    end loop;

    insert into pipeline_runs (game_id, pipeline_version, params)
    values (v_game, payload -> 'run' ->> 'pipeline_version', coalesce(payload -> 'run' -> 'params', '{}'::jsonb));

    return v_game;
end;
$$;

-- Só a API (service role) pode ingerir
revoke all on function public.ingest_game(jsonb) from public, anon, authenticated;
grant execute on function public.ingest_game(jsonb) to service_role;
