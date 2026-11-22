"use client";

import { useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

import { BASKET, courtPolylines, courtZone, toSvg } from "@/lib/court";
import { fmt } from "@/lib/format";
import { project, solveHomography, type Pt } from "@/lib/homography";

import { Court } from "./court";

// Câmera ilustrativa em diagonal (viewBox 600×360): linha de fundo ao longe, no alto.
const CORNERS: Pt[] = [
  [0, 0],
  [15, 0],
  [15, 11],
  [0, 11],
];
const CAMERA: Pt[] = [
  [170, 40],
  [470, 60],
  [585, 335],
  [15, 300],
];
const TO_CAMERA = solveHomography(CORNERS, CAMERA);
const TO_COURT = solveHomography(CAMERA, CORNERS);
const CAMERA_LINES = courtPolylines().map(
  (line) => "M" + line.map((p) => project(TO_CAMERA, p).map((v) => v.toFixed(1)).join(",")).join(" L"),
);
const CAMERA_FLOOR = CAMERA.map((p) => p.join(",")).join(" ");

const clamp = (v: number, max: number) => Math.min(max, Math.max(0, v));

/** Arraste o jogador na visão da câmera e veja onde ele está na quadra, em metros. */
export function HomographyDemo() {
  const [pos, setPos] = useState<Pt>([10.8, 6.2]);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);

  const moveTo = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    const ctm = svg?.getScreenCTM();
    if (!svg || !ctm) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    const [x, y] = project(TO_COURT, [p.x, p.y]);
    setPos([clamp(x, 15), clamp(y, 11)]);
  };

  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const step: Record<string, Pt> = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, -0.25], ArrowDown: [0, 0.25] };
    const d = step[e.key];
    if (!d) return;
    e.preventDefault();
    setPos(([x, y]) => [clamp(x + d[0], 15), clamp(y + d[1], 11)]);
  };

  const foot = project(TO_CAMERA, pos);
  const scale = 0.6 + 0.5 * (foot[1] / 360); // mais perto da câmera, maior
  const distance = Math.hypot(pos[0] - BASKET.x, pos[1] - BASKET.y);
  const points = courtZone(pos[0], pos[1]) === "fora" ? 2 : 1;
  const top = toSvg({ width: 15, length: 11, halfOf5x5: false }, pos[0], pos[1]);
  const rim = toSvg({ width: 15, length: 11, halfOf5x5: false }, BASKET.x, BASKET.y);

  return (
    <div>
      <div className="grid grid-cols-1 items-end gap-4 md:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
        <figure>
          <svg
            ref={svgRef}
            viewBox="0 0 600 360"
            className={`block w-full touch-none rounded-md bg-board-2 select-none ${dragging ? "cursor-grabbing" : "cursor-grab"}`}
            role="slider"
            tabIndex={0}
            aria-label="Posição do jogador na imagem da câmera. Arraste ou use as setas."
            aria-valuetext={`${fmt.num(pos[0])} metros da lateral, ${fmt.num(pos[1])} metros da linha de fundo`}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
              moveTo(e);
            }}
            onPointerMove={(e) => dragging && moveTo(e)}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
            onKeyDown={onKey}
          >
            <polygon points={CAMERA_FLOOR} fill="var(--board-3)" />
            <g fill="none" stroke="var(--chalk)" strokeOpacity={0.8} strokeWidth={2} strokeLinejoin="round">
              {CAMERA_LINES.map((d) => (
                <path key={d} d={d} />
              ))}
            </g>
            <g transform={`translate(${foot[0]} ${foot[1]}) scale(${scale})`}>
              <rect x={-17} y={-74} width={34} height={74} fill="none" stroke="var(--cyan)" strokeWidth={3} />
              <circle r={10} fill="var(--cyan)" />
              <circle r={20} fill="none" stroke="var(--cyan)" strokeOpacity={0.45} strokeWidth={2} />
            </g>
          </svg>
          <figcaption className="mt-2 text-[0.9375rem] text-mute">Imagem da câmera: arraste o jogador</figcaption>
        </figure>
        <figure>
          <Court title="A mesma posição na quadra vista de cima" className="block w-full">
            {() => (
              <g>
                <line x1={rim.x} y1={rim.y} x2={top.x} y2={top.y} stroke="var(--red)" strokeWidth={0.07} strokeDasharray="0.25 0.2" />
                <circle cx={top.x} cy={top.y} r={0.38} fill="var(--cyan)" />
              </g>
            )}
          </Court>
          <figcaption className="mt-2 text-[0.9375rem] text-mute">Quadra em metros, de cima</figcaption>
        </figure>
      </div>
      <dl className="mt-6 grid grid-cols-2 gap-x-8 gap-y-4 sm:grid-cols-4" aria-live="polite">
        <Readout label="da lateral" value={`${fmt.num(pos[0])} m`} />
        <Readout label="da linha de fundo" value={`${fmt.num(pos[1])} m`} />
        <Readout label="até a cesta" value={`${fmt.num(distance)} m`} />
        <Readout label="se arremessar daqui" value={points === 2 ? "2 pontos" : "1 ponto"} accent={points === 2} />
      </dl>
    </div>
  );
}

function Readout({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-[0.9375rem] text-mute">{label}</dt>
      <dd className={`display text-4xl sm:text-5xl ${accent ? "text-red" : "text-chalk"}`}>{value}</dd>
    </div>
  );
}
