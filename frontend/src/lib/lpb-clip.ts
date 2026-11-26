import tracks from "@/data/lpb-tracks.json";

import { courtPolylines } from "./court";
import { project, solveHomography, type Pt } from "./homography";

// Saída real do detector da equipe (backend/ai/models/detector/rfdetr-m-basketball.pth, resolução 576)
// com ByteTrack, sobre 6 s do vídeo bruto do torneio 3x3 da LPB (Dynamite x Desportivo), 1280×720.
// Só as classes de jogador, rastros com pelo menos 1,5 s. O JSON guarda 15 quadros por segundo:
// cada caixa é [id, x1, y1, x2, y2, confiança em %].
export type Box = [number, number, number, number, number, number];

export const { fps: FPS, width: W, height: H } = tracks;

// Homografia desta câmera: os quatro cantos do garrafão (metros, convenção de lib/court) e onde eles caem no
// quadro (pixels de 1280×720). Os dois da linha de fundo saem do cruzamento das retas do garrafão com ela.
// Conferência: o ápice da meia-lua projetado fica a uns 20 px do pintado no piso.
const PAINT_COURT: Pt[] = [
  [5.05, 5.8],
  [9.95, 5.8],
  [5.05, 0],
  [9.95, 0],
];
const PAINT_IMAGE: Pt[] = [
  [507, 498],
  [760, 407],
  [1062, 658],
  [1213, 479],
];
const TO_IMAGE = solveHomography(PAINT_COURT, PAINT_IMAGE);

const toPath = (line: Pt[]) => "M" + line.map((p) => project(TO_IMAGE, p).map((v) => v.toFixed(1)).join(",")).join(" L");
const [outline, ...markings] = courtPolylines();
/** A meia quadra 3x3 levada para a imagem: o piso e as linhas pintadas. */
export const COURT_FLOOR = toPath(outline) + " Z";
export const COURT_LINES = [toPath(outline) + " Z", ...markings.map(toPath)];

// Quem é quem. O ByteTrack trocou IDs nas oclusões (o 6 passa do laranja para o #69 entre os quadros 47
// e 52), então a identidade foi conferida no vídeo: [id do rastreador, primeiro quadro, último quadro, jogador].
const IDENTITY: [number, number, number, number][] = [
  [4, 0, 89, 1],
  [3, 0, 89, 2],
  [6, 0, 47, 3],
  [15, 0, 89, 3],
  [2, 0, 89, 4],
  [1, 0, 89, 5],
  [6, 52, 89, 5],
  [8, 0, 89, 6],
  [16, 0, 89, 6],
];

export const TEAMS = [
  { name: "Dynamite", color: "#ff8a3d", players: [1, 2, 3] },
  { name: "Desportivo", color: "#eef3ff", players: [4, 5, 6] },
] as const;

export const teamOf = (player: number) => TEAMS.find((t) => (t.players as readonly number[]).includes(player)) ?? TEAMS[0];

function playerOf(track: number, frame: number): number | undefined {
  return IDENTITY.find(([t, from, to]) => t === track && frame >= from && frame <= to)?.[3];
}

/** Os quadros do clipe só com os seis jogadores da nossa quadra, numerados de 1 a 6. Quem não está na
 * lista acima (a quadra do fundo, o banco, a arbitragem) fica de fora. */
export const FRAMES: Box[][] = (tracks.frames as Box[][]).map((frame, i) =>
  frame.flatMap(([track, ...rest]) => {
    const player = playerOf(track, i);
    return player ? [[player, ...rest] as Box] : [];
  }),
);
