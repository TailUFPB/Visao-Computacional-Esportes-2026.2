// Acesso aos dados do site. Com SPOTAI_API_URL usa a API (backend/api);
// sem ela, usa os jogos publicados em src/data/games (publish_results.py --to-site)
// e, se ainda não houver nenhum, os de demonstração de src/data/demo (dados sintéticos).

import { cacheLife } from "next/cache";

import demoA from "@/data/demo/demo-azul-vs-branco.json";
import demoB from "@/data/demo/demo-claros-vs-escuros.json";
import { GAMES } from "@/data/games";
import type { Envelope, GameDetail, GameSummary, IngestPayload, PlayerDetail } from "./types";

const API_URL = process.env.SPOTAI_API_URL?.replace(/\/$/, "");

export const usingDemoData = !API_URL && GAMES.length === 0;

function toDetail(payload: IngestPayload): GameDetail {
  const g = payload.game;
  return {
    league: null,
    played_at: null,
    video_url: null,
    court_template: "fiba",
    fps: null,
    duration_s: null,
    ...g,
    teams: payload.teams,
    players: [...payload.players].sort((a, b) => b.distance_m - a.distance_m),
    shots: payload.shots,
    heatmap: payload.heatmap,
    players_count: payload.players.length,
    shots_count: payload.shots.length,
    total_distance_m: Math.round(payload.players.reduce((s, p) => s + p.distance_m, 0) * 100) / 100,
  };
}

function toSummary(game: GameDetail): GameSummary {
  const summary: Partial<GameDetail> = { ...game };
  delete summary.teams;
  delete summary.players;
  delete summary.shots;
  delete summary.heatmap;
  return summary as GameSummary;
}

const LOCAL_SOURCES: unknown[] = GAMES.length ? GAMES : [demoB, demoA];
const LOCAL_GAMES: GameDetail[] = LOCAL_SOURCES.map((d) => toDetail(d as IngestPayload));

async function request<T>(path: string): Promise<T | null> {
  const response = await fetch(`${API_URL}${path}`, { headers: { Accept: "application/json" } });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`A API respondeu ${response.status} em ${path}`);
  const body = (await response.json()) as Envelope<T>;
  if (body.error) throw new Error(body.error);
  return body.data;
}

export async function getGames(): Promise<GameSummary[]> {
  "use cache";
  cacheLife("minutes");
  if (!API_URL) return LOCAL_GAMES.map(toSummary);
  return (await request<GameSummary[]>("/v1/games")) ?? [];
}

export async function getGame(slug: string): Promise<GameDetail | null> {
  "use cache";
  cacheLife("minutes");
  if (!API_URL) return LOCAL_GAMES.find((g) => g.slug === slug) ?? null;
  return request<GameDetail>(`/v1/games/${encodeURIComponent(slug)}`);
}

export async function getPlayer(slug: string, trackId: number): Promise<PlayerDetail | null> {
  "use cache";
  cacheLife("minutes");
  if (!API_URL) {
    const game = LOCAL_GAMES.find((g) => g.slug === slug);
    const player = game?.players.find((p) => p.track_id === trackId);
    if (!game || !player) return null;
    return {
      ...player,
      game_slug: slug,
      team: game.teams.find((t) => t.key === player.team_key) ?? null,
      shots: game.shots.filter((s) => s.track_id === trackId),
    };
  }
  return request<PlayerDetail>(`/v1/games/${encodeURIComponent(slug)}/players/${trackId}`);
}
