// Espelho dos modelos de backend/api/spotai_api/schemas.py (contrato results.json v1).

export type Heatmap = { cell_m: number; grid: number[][] };

export type Team = {
  key: string;
  name: string;
  color: string | null;
  distance_m: number;
  heatmap?: Heatmap | null;
};

export type Player = {
  track_id: number;
  team_key: string | null;
  label: string | null;
  distance_m: number;
  avg_speed_kmh: number;
  max_speed_kmh: number;
  area_m2: number;
  active_time_s: number;
  frames: number;
  heatmap?: Heatmap | null;
};

export type Shot = {
  frame: number;
  track_id: number | null;
  x_m: number;
  y_m: number;
  result: "make" | "miss" | null;
};

export type GameMeta = {
  slug: string;
  title: string;
  league: string | null;
  played_at: string | null;
  video_url: string | null;
  court_template: string;
  court_width_m: number;
  court_length_m: number;
  fps: number | null;
  duration_s: number | null;
};

export type GameSummary = GameMeta & {
  players_count: number;
  shots_count: number;
  total_distance_m: number;
};

export type GameDetail = GameSummary & {
  teams: Team[];
  players: Player[];
  shots: Shot[];
  heatmap: Heatmap | null;
};

export type PlayerDetail = Player & {
  game_slug: string;
  team: Team | null;
  shots: Shot[];
};

export type IngestPayload = {
  schema_version: 1;
  game: Partial<GameMeta> & Pick<GameMeta, "slug" | "title" | "court_width_m" | "court_length_m">;
  teams: Team[];
  players: Player[];
  shots: Shot[];
  heatmap: Heatmap | null;
};

export type Envelope<T> = { data: T | null; error: string | null; meta: { total?: number } | null };
