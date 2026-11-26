"use client";

import { useEffect, useRef } from "react";

// Ponta de marcador vermelho como cursor; o ponto ativo é a ponta, embaixo à esquerda.
const CURSOR = `url("data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 28 28"><path d="M3 25l3-9L19 3l6 6L12 22z" fill="#ff5d73" stroke="#100c0e" stroke-width="2" stroke-linejoin="round"/><path d="M3 25l3-9 6 6z" fill="#eef3ff" stroke="#100c0e" stroke-width="2" stroke-linejoin="round"/></svg>',
)}") 3 25, crosshair`;

const LIFE = 650; // ms até o risco sumir

/** Envolve uma área interativa: o cursor vira marcador e deixa um risco curto que se apaga. */
export function MarkerTrail({ children }: { children: React.ReactNode }) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const el = wrap.current;
    const cv = canvas.current;
    const ctx = cv?.getContext("2d");
    if (!el || !cv || !ctx || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let points: { x: number; y: number; t: number }[] = [];
    let raf = 0;

    const draw = () => {
      raf = 0;
      const now = performance.now();
      points = points.filter((p) => now - p.t < LIFE);
      const dpr = window.devicePixelRatio || 1;
      const { width, height } = el.getBoundingClientRect();
      if (cv.width !== Math.round(width * dpr) || cv.height !== Math.round(height * dpr)) {
        cv.width = Math.round(width * dpr);
        cv.height = Math.round(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.lineCap = "round";
      ctx.lineWidth = 3;
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1];
        const b = points[i];
        if (b.t - a.t > 120) continue; // o cursor saiu e voltou: não liga os dois pontos
        ctx.strokeStyle = `rgb(255 93 115 / ${0.7 * (1 - (now - b.t) / LIFE)})`;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      if (points.length) raf = requestAnimationFrame(draw);
    };

    const onMove = (e: PointerEvent) => {
      if (e.pointerType !== "mouse") return;
      const r = el.getBoundingClientRect();
      points.push({ x: e.clientX - r.left, y: e.clientY - r.top, t: performance.now() });
      if (!raf) raf = requestAnimationFrame(draw);
    };
    el.addEventListener("pointermove", onMove);
    return () => {
      el.removeEventListener("pointermove", onMove);
      cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div ref={wrap} className="relative" style={{ cursor: CURSOR }}>
      {children}
      <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden />
    </div>
  );
}
