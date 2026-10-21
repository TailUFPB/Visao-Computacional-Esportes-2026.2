// Atributos do jogador (0–99) estimados a partir do rastreamento, para o radar da página do jogador.
// As faixas são fixas (não relativas ao jogo) para a nota ser comparável entre partidas.

import { courtZone, type CourtZone } from "./court";
import type { GameDetail, Heatmap, Player, Shot } from "./types";

// IDs com pouco tempo em quadra costumam ser fragmentos do rastreamento
export const MIN_ACTIVE_S = 3;

export type AttributeKey = "vel" | "int" | "res" | "cob" | "atq" | "pre";

export const ATTRIBUTES: { key: AttributeKey; short: string; label: string; hint: string }[] = [
  { key: "vel", short: "VEL", label: "Velocidade", hint: "pico de velocidade" },
  { key: "int", short: "INT", label: "Intensidade", hint: "velocidade média em quadra" },
  { key: "res", short: "RES", label: "Resistência", hint: "fração do jogo em quadra" },
  { key: "cob", short: "COB", label: "Cobertura", hint: "área da quadra percorrida" },
  { key: "atq", short: "ATQ", label: "Ataque", hint: "arremessos por 10 min em quadra" },
  { key: "pre", short: "PRE", label: "Precisão", hint: "aproveitamento nos arremessos" },
];

// Valor bruto que vira 0 e 99. Escolhidas pelo que é plausível num jogo de 3x3 amador/semi.
const RANGES: Record<AttributeKey, [number, number]> = {
  vel: [12, 28], // km/h: 28 é sprint de atleta bem rápido
  int: [3, 10], // km/h médios enquanto está em quadra
  res: [0.3, 1], // fração do vídeo em quadra
  cob: [10, 110], // m²: a meia quadra FIBA tem 165 m²
  atq: [0, 12], // arremessos por 10 min: um time de 3x3 arremessa ~25 vezes em 10 min
  pre: [0.2, 0.7], // aproveitamento suavizado
};

// Arremessos "fantasmas" somados ao aproveitamento para amostras pequenas não darem 0% ou 100%
const PRIOR_MAKES = 2;
const PRIOR_ATTEMPTS = 4;

export type Attributes = Record<AttributeKey, number | null>;

const scale = (key: AttributeKey, value: number) => {
  const [lo, hi] = RANGES[key];
  return Math.round(Math.min(99, Math.max(0, ((value - lo) / (hi - lo)) * 99)));
};

export function shootingSplit(shots: Shot[]) {
  const makes = shots.filter((s) => s.result === "make").length;
  const judged = shots.filter((s) => s.result != null).length;
  return { attempts: shots.length, makes, judged, pct: judged ? makes / judged : null };
}

export function computeAttributes(player: Player, game: GameDetail): Attributes {
  const shots = game.shots.filter((s) => s.track_id === player.track_id);
  const longest = Math.max(1, ...game.players.map((p) => p.active_time_s));
  const presence = player.active_time_s / (game.duration_s || longest);
  const minutes = player.active_time_s / 60;
  const { makes, judged } = shootingSplit(shots);
  return {
    vel: scale("vel", player.max_speed_kmh),
    int: scale("int", player.avg_speed_kmh),
    res: scale("res", presence),
    cob: scale("cob", player.area_m2),
    atq: minutes > 0 ? scale("atq", (shots.length / minutes) * 10) : 0,
    pre: judged ? scale("pre", (makes + PRIOR_MAKES) / (judged + PRIOR_ATTEMPTS)) : null,
  };
}

export const regularPlayers = (game: GameDetail) => game.players.filter((p) => p.active_time_s >= MIN_ACTIVE_S);

/** Média dos atributos dos jogadores do jogo (sem os fragmentos de rastreamento). */
export function gameAverage(game: GameDetail): Attributes {
  const all = regularPlayers(game).map((p) => computeAttributes(p, game));
  const entries = ATTRIBUTES.map(({ key }) => {
    const values = all.map((a) => a[key]).filter((v): v is number => v != null);
    return [key, values.length ? Math.round(values.reduce((s, v) => s + v, 0) / values.length) : null];
  });
  return Object.fromEntries(entries) as Attributes;
}

export function overall(attrs: Attributes) {
  const values = Object.values(attrs).filter((v): v is number => v != null);
  return values.length ? Math.round(values.reduce((s, v) => s + v, 0) / values.length) : 0;
}

// Rótulo pelo par de atributos mais altos (a ordem dentro do par não importa)
const ARCHETYPES: [AttributeKey, AttributeKey, string][] = [
  ["vel", "int", "Motor"],
  ["vel", "cob", "Flecha"],
  ["vel", "atq", "Atacante de transição"],
  ["vel", "pre", "Finalizador rápido"],
  ["vel", "res", "Incansável"],
  ["int", "res", "Pulmão do time"],
  ["int", "cob", "Onipresente"],
  ["int", "atq", "Agressivo"],
  ["int", "pre", "Cirúrgico em movimento"],
  ["res", "cob", "Âncora"],
  ["res", "atq", "Referência ofensiva"],
  ["res", "pre", "Confiável"],
  ["cob", "atq", "Criador"],
  ["cob", "pre", "Versátil"],
  ["atq", "pre", "Arremessador"],
];
const BALANCED_SPREAD = 12;

export function archetype(attrs: Attributes) {
  const ranked = ATTRIBUTES.map(({ key }) => ({ key, value: attrs[key] ?? -1 })).sort((a, b) => b.value - a.value);
  const values = ranked.filter((r) => r.value >= 0).map((r) => r.value);
  if (values.length < 2 || Math.max(...values) - Math.min(...values) < BALANCED_SPREAD) return "Equilibrado";
  const [a, b] = [ranked[0].key, ranked[1].key];
  return ARCHETYPES.find(([x, y]) => (x === a && y === b) || (x === b && y === a))?.[2] ?? "Equilibrado";
}

/** Fração dos jogadores do jogo que o jogador supera numa métrica (0–100). */
export function percentile(player: Player, game: GameDetail, value: (p: Player) => number) {
  const others = regularPlayers(game).filter((p) => p.track_id !== player.track_id);
  if (!others.length) return null;
  const below = others.filter((p) => value(p) < value(player)).length;
  return Math.round((below / others.length) * 100);
}

export type ZoneSplit = Record<CourtZone, { attempts: number; makes: number; judged: number }>;

export function shotsByZone(shots: Shot[]): ZoneSplit {
  const split: ZoneSplit = {
    garrafao: { attempts: 0, makes: 0, judged: 0 },
    media: { attempts: 0, makes: 0, judged: 0 },
    fora: { attempts: 0, makes: 0, judged: 0 },
  };
  for (const s of shots) {
    const zone = split[courtZone(s.x_m, s.y_m)];
    zone.attempts += 1;
    if (s.result != null) zone.judged += 1;
    if (s.result === "make") zone.makes += 1;
  }
  return split;
}

/** Fração do tempo do heatmap em cada zona (centro de cada célula). */
export function heatmapByZone(heatmap: Heatmap): Record<CourtZone, number> {
  const totals: Record<CourtZone, number> = { garrafao: 0, media: 0, fora: 0 };
  const c = heatmap.cell_m;
  heatmap.grid.forEach((row, iy) =>
    row.forEach((value, ix) => {
      if (value > 0) totals[courtZone((ix + 0.5) * c, (iy + 0.5) * c)] += value;
    }),
  );
  const sum = totals.garrafao + totals.media + totals.fora || 1;
  return { garrafao: totals.garrafao / sum, media: totals.media / sum, fora: totals.fora / sum };
}
