"use client";

import { useEffect, useRef, useState } from "react";

import tracks from "@/data/lpb-tracks.json";

// Saída real do detector da equipe (backend/ai/models/detector/rfdetr-m-basketball.pth, resolução 576)
// com ByteTrack, sobre 6 s do vídeo bruto do torneio 3x3 da LPB (Dynamite x Desportivo), 1280×720.
// Só as classes de jogador, rastros com pelo menos 1,5 s. O JSON guarda 15 quadros por segundo:
// cada caixa é [id, x1, y1, x2, y2, confiança em %]. Banco e mesa também aparecem: o filtro de quadra
// é que tira essas caixas depois, por isso elas ficam aqui.
type Box = [number, number, number, number, number, number];
const FRAMES = tracks.frames as Box[][];
const { fps: FPS, width: W, height: H } = tracks;
const TRAIL = 24; // quadros de rastro (1,6 s)

const MODES = [
  { id: "video", label: "Só o vídeo" },
  { id: "caixas", label: "Detecção" },
  { id: "rastro", label: "Rastro" },
] as const;
type Mode = (typeof MODES)[number]["id"];

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Caixas no instante `time`, interpolando entre os dois quadros de dados vizinhos. */
function boxesAt(time: number): { index: number; boxes: Box[] } {
  const f = Math.max(0, Math.min(FRAMES.length - 1, time * FPS));
  const i0 = Math.floor(f);
  const i1 = Math.min(FRAMES.length - 1, i0 + 1);
  const t = f - i0;
  const next = new Map(FRAMES[i1].map((b) => [b[0], b]));
  const boxes = FRAMES[i0].map((a) => {
    const b = next.get(a[0]);
    return b ? ([a[0], lerp(a[1], b[1], t), lerp(a[2], b[2], t), lerp(a[3], b[3], t), lerp(a[4], b[4], t), a[5]] as Box) : a;
  });
  return { index: i0, boxes };
}

/** Pontos do pé (centro da base da caixa) de cada jogador nos últimos quadros. */
function trailsAt(index: number): Map<number, string> {
  const pts = new Map<number, string[]>();
  for (let i = Math.max(0, index - TRAIL); i <= index; i++) {
    for (const [id, x1, , x2, y2] of FRAMES[i]) {
      const list = pts.get(id) ?? [];
      list.push(`${(x1 + x2) / 2},${y2}`);
      pts.set(id, list);
    }
  }
  return new Map([...pts].map(([id, list]) => [id, list.join(" ")]));
}

export function LiveFrame({ className }: { className?: string }) {
  const video = useRef<HTMLVideoElement>(null);
  const [mode, setMode] = useState<Mode>("caixas");
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);

  // Toca sozinho só quando a pessoa aceita movimento e o vídeo está na tela.
  useEffect(() => {
    const el = video.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let wanted = true;
    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting && wanted) el.play().catch(() => {});
        else if (!entry.isIntersecting && !el.paused) {
          el.pause();
          wanted = true;
        }
      },
      { threshold: 0.25 },
    );
    const onPause = () => {
      // pausa pedida pela pessoa (com o vídeo na tela) não deve ser desfeita ao rolar
      const r = el.getBoundingClientRect();
      if (r.bottom > 0 && r.top < window.innerHeight) wanted = false;
    };
    const onPlay = () => (wanted = true);
    el.addEventListener("pause", onPause);
    el.addEventListener("play", onPlay);
    io.observe(el);
    return () => {
      io.disconnect();
      el.removeEventListener("pause", onPause);
      el.removeEventListener("play", onPlay);
    };
  }, []);

  // As caixas seguem o relógio do próprio vídeo.
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      if (video.current) setTime(video.current.currentTime);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  const { index, boxes } = boxesAt(time);
  const trails = mode === "rastro" ? trailsAt(index) : null;

  return (
    <figure className={className}>
      <div className="relative overflow-hidden rounded-lg bg-board-2">
        <video
          ref={video}
          src="/jogo/clipe-lpb.mp4"
          poster="/jogo/clipe-lpb.jpg"
          width={W}
          height={H}
          muted
          loop
          playsInline
          preload="metadata"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          className="block h-auto w-full"
          aria-label="Trecho de seis segundos de um jogo do torneio 3x3 da Liga Paraibana: jogadores de laranja e de preto em quadra, com o placar Dynamite 4 x 3 Desportivo"
        />
        {mode !== "video" ? (
          <svg viewBox={`0 0 ${W} ${H}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
            {trails
              ? boxes.map(([id, x1, , x2, y2]) => (
                  <g key={id}>
                    <polyline
                      points={trails.get(id)}
                      fill="none"
                      stroke="#1ec8ff"
                      strokeWidth={5}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <circle cx={(x1 + x2) / 2} cy={y2} r={9} fill="#eef3ff" stroke="#100c0e" strokeWidth={3} />
                  </g>
                ))
              : boxes.map(([id, x1, y1, x2, y2]) => (
                  <g key={id}>
                    <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#1ec8ff" strokeWidth={3} />
                    <g className="hidden sm:block">
                      <rect x={x1 - 1.5} y={y1 - 26} width={id > 9 ? 34 : 24} height={26} fill="#1ec8ff" />
                      <text x={x1 + 5} y={y1 - 7} fill="#100c0e" fontSize={18} fontWeight={700}>
                        {id}
                      </text>
                    </g>
                  </g>
                ))}
          </svg>
        ) : null}
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-3">
        <div role="group" aria-label="O que mostrar sobre o vídeo" className="flex rounded-full bg-board-2 p-1">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={mode === m.id}
              onClick={() => setMode(m.id)}
              className={`rounded-full px-4 py-2 font-semibold transition-colors ${
                mode === m.id ? "bg-chalk text-board" : "text-mute hover:text-chalk"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => (video.current?.paused ? video.current.play().catch(() => {}) : video.current?.pause())}
          className="inline-flex items-center gap-2 rounded-full bg-board-2 px-4 py-3 font-semibold text-chalk transition-colors hover:bg-board-3"
        >
          <svg viewBox="0 0 16 16" className="h-4 w-4" fill="currentColor" aria-hidden>
            {playing ? <path d="M3 2h4v12H3zM9 2h4v12H9z" /> : <path d="M4 2l10 6-10 6z" />}
          </svg>
          {playing ? "Pausar" : "Tocar"}
        </button>
      </div>
      <figcaption className="mt-3 max-w-2xl text-[0.9375rem] text-mute">
        {mode === "rastro"
          ? "O ponto do pé de cada jogador no último segundo e meio. É esse ponto que a homografia leva para a quadra, em metros."
          : "Seis segundos de verdade do torneio da LPB, com o que o nosso RF-DETR encontrou: cada jogador rastreado com o seu número. Banco e mesa também entram; o filtro de quadra tira essas caixas depois."}
      </figcaption>
    </figure>
  );
}
