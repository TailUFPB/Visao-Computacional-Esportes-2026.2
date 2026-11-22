// Geometria da quadra em metros (mesma convenção de libs/homography):
// x ao longo da linha de fundo, y a partir dela. No SVG a linha de fundo fica embaixo.

export type CourtSpec = { width: number; length: number; halfOf5x5: boolean };

export const BASKET = { x: 7.5, y: 1.575 };
const KEY_LEFT = 5.05;
const KEY_RIGHT = 9.95;
const FREE_THROW_Y = 5.8;
const ARC_RADIUS = 6.75;
const CORNER_X = 0.9;
const CIRCLE_RADIUS = 1.8;
const NO_CHARGE_RADIUS = 1.25;

export function courtSpec(template: string, width = 15, length = 11): CourtSpec {
  return { width, length, halfOf5x5: template === "half" || length > 12 };
}

/** Converte metros da quadra para coordenadas do SVG (y invertido, fundo embaixo). */
export const toSvg = (spec: CourtSpec, x: number, y: number) => ({ x, y: spec.length - y });

function arc(spec: CourtSpec, cx: number, cy: number, r: number, fromDeg: number, toDeg: number, steps = 48) {
  const pts: string[] = [];
  for (let i = 0; i <= steps; i++) {
    const a = ((fromDeg + ((toDeg - fromDeg) * i) / steps) * Math.PI) / 180;
    const p = toSvg(spec, cx + r * Math.cos(a), cy + r * Math.sin(a));
    pts.push(`${i ? "L" : "M"}${p.x.toFixed(3)},${p.y.toFixed(3)}`);
  }
  return pts.join(" ");
}

function line(spec: CourtSpec, x1: number, y1: number, x2: number, y2: number) {
  const a = toSvg(spec, x1, y1);
  const b = toSvg(spec, x2, y2);
  return `M${a.x},${a.y} L${b.x},${b.y}`;
}

/** Caminhos SVG das linhas pintadas. */
export function courtPaths(spec: CourtSpec): string[] {
  const joinY = BASKET.y + Math.sqrt(ARC_RADIUS ** 2 - (BASKET.x - CORNER_X) ** 2);
  const joinDeg = (Math.atan2(joinY - BASKET.y, CORNER_X - BASKET.x) * 180) / Math.PI;
  const paths = [
    line(spec, KEY_LEFT, 0, KEY_LEFT, FREE_THROW_Y),
    line(spec, KEY_RIGHT, 0, KEY_RIGHT, FREE_THROW_Y),
    line(spec, KEY_LEFT, FREE_THROW_Y, KEY_RIGHT, FREE_THROW_Y),
    arc(spec, BASKET.x, FREE_THROW_Y, CIRCLE_RADIUS, 0, 180),
    line(spec, CORNER_X, 0, CORNER_X, joinY),
    line(spec, spec.width - CORNER_X, 0, spec.width - CORNER_X, joinY),
    arc(spec, BASKET.x, BASKET.y, ARC_RADIUS, 180 - joinDeg, joinDeg),
    arc(spec, BASKET.x, BASKET.y, NO_CHARGE_RADIUS, 0, 180),
    line(spec, 6.6, 1.2, 8.4, 1.2), // tabela
  ];
  if (spec.halfOf5x5) paths.push(arc(spec, BASKET.x, spec.length, CIRCLE_RADIUS, 180, 360));
  return paths;
}

/** Ponto do aro no SVG. */
export const rim = (spec: CourtSpec) => toSvg(spec, BASKET.x, BASKET.y);

export type CourtZone = "garrafao" | "media" | "fora";

export const ZONE_LABELS: Record<CourtZone, string> = {
  garrafao: "Garrafão",
  media: "Meia distância",
  fora: "Fora do arco",
};

/** Zona de um ponto em metros: garrafão, dentro do arco ou fora dele (2 pontos no 3x3). */
export function courtZone(x: number, y: number): CourtZone {
  if (x >= KEY_LEFT && x <= KEY_RIGHT && y <= FREE_THROW_Y) return "garrafao";
  const inCorner = Math.abs(x - BASKET.x) > BASKET.x - CORNER_X;
  if (inCorner || Math.hypot(x - BASKET.x, y - BASKET.y) > ARC_RADIUS) return "fora";
  return "media";
}

/** Linhas pintadas como listas de pontos em metros (x, y), com os trechos retos já subdivididos.
 * Serve para desenhar a quadra em perspectiva: cada ponto passa pela homografia. */
export function courtPolylines(width = 15, length = 11): [number, number][][] {
  const joinY = BASKET.y + Math.sqrt(ARC_RADIUS ** 2 - (BASKET.x - CORNER_X) ** 2);
  const seg = (a: [number, number], b: [number, number], n = 12) =>
    Array.from({ length: n + 1 }, (_, i) => [a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n] as [number, number]);
  const arcPts = (cx: number, cy: number, r: number, fromDeg: number, toDeg: number, n = 48) =>
    Array.from({ length: n + 1 }, (_, i) => {
      const a = ((fromDeg + ((toDeg - fromDeg) * i) / n) * Math.PI) / 180;
      return [cx + r * Math.cos(a), cy + r * Math.sin(a)] as [number, number];
    });
  const joinDeg = (Math.atan2(joinY - BASKET.y, CORNER_X - BASKET.x) * 180) / Math.PI;
  return [
    [...seg([0, 0], [width, 0]), ...seg([width, 0], [width, length]).slice(1), ...seg([width, length], [0, length]).slice(1), ...seg([0, length], [0, 0]).slice(1)],
    [...seg([KEY_LEFT, 0], [KEY_LEFT, FREE_THROW_Y]), ...seg([KEY_LEFT, FREE_THROW_Y], [KEY_RIGHT, FREE_THROW_Y]).slice(1), ...seg([KEY_RIGHT, FREE_THROW_Y], [KEY_RIGHT, 0]).slice(1)],
    arcPts(BASKET.x, FREE_THROW_Y, CIRCLE_RADIUS, 0, 180, 24),
    [...seg([width - CORNER_X, 0], [width - CORNER_X, joinY], 6), ...arcPts(BASKET.x, BASKET.y, ARC_RADIUS, 180 - joinDeg, joinDeg).reverse(), ...seg([CORNER_X, joinY], [CORNER_X, 0], 6)],
    arcPts(BASKET.x, BASKET.y, NO_CHARGE_RADIUS, 0, 180, 16),
    seg([6.6, 1.2], [8.4, 1.2], 4),
  ];
}
