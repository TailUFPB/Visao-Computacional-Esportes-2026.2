"use client";

import { useEffect, useRef, useState } from "react";

import { BASKET, toSvg } from "@/lib/court";

import { Court } from "./court";

// As etapas são uma sequência de verdade, então viram uma jogada numerada desenhada na quadra.
export const STEPS: { title: string; text: string; at: [number, number] }[] = [
  {
    title: "Vídeo",
    text: "Câmera fixa em diagonal, cobrindo a meia quadra.",
    at: [1.8, 9.6],
  },
  {
    title: "Calibração",
    text: "Pontos, linhas e arcos da quadra FIBA 3x3 marcados uma vez por câmera.",
    at: [4.9, 9.3],
  },
  {
    title: "Detecção e tracking",
    text: "RF-DETR encontra os jogadores; o rastreador mantém o mesmo ID entre quadros.",
    at: [2.5, 5.6],
  },
  {
    title: "Homografia",
    text: "O ponto do pé de cada jogador vira coordenada real, em metros.",
    at: [3.9, 2.4],
  },
  {
    title: "Filtro de quadra",
    text: "Só conta quem está na área de jogo: banco, torcida e aquecimento ficam de fora.",
    at: [7.5, 7.7],
  },
  {
    title: "Times",
    text: "As cores dos uniformes de cada jogo separam os dois times, sem treinar modelo novo.",
    at: [11.3, 9.2],
  },
  {
    title: "Arremessos",
    text: "Estimativa de pose (YOLO-pose) e um classificador detectam cada tentativa.",
    at: [12.7, 4.6],
  },
  {
    title: "Estatísticas",
    text: "Distância, velocidade, área, mapas de calor e arremessos por jogador e por time.",
    at: [10.4, 3.1],
  },
];

const SPEC = { width: 15, length: 11, halfOf5x5: false };

/** A jogada: caminho tracejado de marcador azul passando pelas 8 etapas, terminando na cesta. */
export function PipelinePlay() {
  const [active, setActive] = useState<number | null>(null);
  // Quanto da jogada já foi riscado (0 a 1). Começa completa: sem JS ou sem movimento, nada some.
  const [drawn, setDrawn] = useState(1);
  const board = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = board.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    const measure = () => {
      raf = 0;
      const r = el.getBoundingClientRect();
      const p = (window.innerHeight * 0.92 - r.top) / (r.height * 1.05);
      setDrawn(Math.max(0, Math.min(1, p)));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(measure);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      cancelAnimationFrame(raf);
    };
  }, []);
  const pts = STEPS.map((s) => toSvg(SPEC, s.at[0], s.at[1]));
  const rim = toSvg(SPEC, BASKET.x, BASKET.y);
  const path = pts
    .map((p, i) => {
      if (i === 0) return `M${p.x},${p.y}`;
      const q = pts[i - 1];
      const cx = (q.x + p.x) / 2 + 0.5;
      const cy = (q.y + p.y) / 2 - 0.5;
      return `Q${cx},${cy} ${p.x},${p.y}`;
    })
    .join(" ");
  // Em que fração do caminho fica cada etapa, para o número acender quando o risco chega nele.
  const lengths = pts.map((p, i) => (i === 0 ? 0 : Math.hypot(p.x - pts[i - 1].x, p.y - pts[i - 1].y)));
  const total = lengths.reduce((a, b) => a + b, 0);
  const reachedAt = lengths.map((_, i) => lengths.slice(0, i + 1).reduce((a, b) => a + b, 0) / total);

  return (
    <div className="grid grid-cols-1 items-start gap-10 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
      <div ref={board} className="lg:sticky lg:top-6">
        <Court title="Meia quadra com as oito etapas do SpotAI desenhadas como uma jogada" className="block w-full">
          {() => (
            <g>
              <mask id="play-drawn" maskUnits="userSpaceOnUse" x={-1} y={-1} width={17} height={13}>
                <path
                  d={path}
                  fill="none"
                  stroke="#fff"
                  strokeWidth={0.4}
                  pathLength={1}
                  strokeDasharray={1}
                  strokeDashoffset={1 - drawn}
                />
              </mask>
              <path
                d={path}
                mask="url(#play-drawn)"
                fill="none"
                stroke="var(--cyan)"
                strokeWidth={0.09}
                strokeDasharray="0.32 0.24"
                strokeLinecap="round"
              />
              <path
                opacity={drawn > 0.985 ? 1 : 0}
                style={{ transition: "opacity .3s" }}
                d={`M${pts[7].x},${pts[7].y} L${rim.x + 0.35},${rim.y - 0.25}`}
                stroke="var(--red)"
                strokeWidth={0.09}
                strokeLinecap="round"
              />
              {pts.map((p, i) => {
                const on = active === i;
                const reached = on || drawn >= reachedAt[i] - 0.01;
                return (
                  <g key={i} opacity={reached ? 1 : 0.28} style={{ transition: "opacity .3s" }}>
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={on ? 0.56 : 0.44}
                      fill={on ? "var(--red)" : "var(--board)"}
                      stroke="var(--red)"
                      strokeWidth={0.09}
                    />
                    <text
                      x={p.x}
                      y={p.y}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize={0.48}
                      fontWeight={800}
                      fill={on ? "var(--board)" : "var(--red)"}
                    >
                      {i + 1}
                    </text>
                    <text
                      x={p.x}
                      y={p.y + (STEPS[i].at[1] > 9 ? -0.85 : 0.98)}
                      textAnchor="middle"
                      fontSize={0.42}
                      fontWeight={on ? 700 : 500}
                      fill="var(--chalk)"
                      stroke="var(--board-2)"
                      strokeWidth={0.14}
                      paintOrder="stroke"
                      strokeLinejoin="round"
                    >
                      {STEPS[i].title.split(" ")[0].toLowerCase()}
                    </text>
                  </g>
                );
              })}
            </g>
          )}
        </Court>
      </div>
      <ol className="space-y-1">
        {STEPS.map((s, i) => (
          <li
            key={s.title}
            tabIndex={0}
            onMouseEnter={() => setActive(i)}
            onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(i)}
            onBlur={() => setActive(null)}
            className={`grid grid-cols-[2.25rem_1fr] gap-x-3 rounded-lg px-3 py-3 transition-colors outline-offset-0 ${active === i ? "bg-board-2" : ""}`}
          >
            <span className="display text-3xl text-red" aria-hidden>
              {i + 1}
            </span>
            <div>
              <h3 className="font-semibold">{s.title}</h3>
              <p className="mt-0.5 text-mute">{s.text}</p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
