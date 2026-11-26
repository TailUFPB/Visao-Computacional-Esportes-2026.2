"use client";

import { useEffect, useRef, useState } from "react";

import { COURT_FLOOR, COURT_LINES, FPS, FRAMES, H, TEAMS, W, teamOf, type Box } from "@/lib/lpb-clip";

const COURT_LAYER = "quadra";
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

const GAP = 3; // quadros sem o jogador a partir dos quais o rastro recomeça em vez de ligar os pontos

/** Caminho do ponto do pé (centro da base da caixa) de cada jogador nos últimos quadros. */
function trailsAt(index: number): Map<number, string> {
  const paths = new Map<number, { last: number; d: string }>();
  for (let i = Math.max(0, index - TRAIL); i <= index; i++) {
    for (const [id, x1, , x2, y2] of FRAMES[i]) {
      const pt = `${(x1 + x2) / 2},${y2}`;
      const prev = paths.get(id);
      const d = !prev ? `M${pt}` : `${prev.d} ${i - prev.last > GAP ? "M" : "L"}${pt}`;
      paths.set(id, { last: i, d });
    }
  }
  return new Map([...paths].map(([id, { d }]) => [id, d]));
}


export function LiveFrame({ className }: { className?: string }) {
  const video = useRef<HTMLVideoElement>(null);
  const [mode, setMode] = useState<Mode>("caixas");
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  // Camadas que a pessoa desligou na legenda: o nome de um time ou "quadra".
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const toggle = (layer: string) =>
    setHidden((prev) => {
      const next = new Set(prev);
      if (!next.delete(layer)) next.add(layer);
      return next;
    });

  // Toca sozinho só quando a pessoa aceita movimento e o vídeo está na tela.
  useEffect(() => {
    const el = video.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const MIN_VISIBLE = 0.25;
    let wanted = true; // false quando a própria pessoa pausou
    let autoPaused = false; // a pausa em curso foi do observer, não da pessoa
    const io = new IntersectionObserver(
      ([entry]) => {
        // isIntersecting continua true com uma fresta à vista; quem decide é a fração visível.
        const visible = entry.intersectionRatio >= MIN_VISIBLE;
        if (visible && wanted) el.play().catch(() => {});
        else if (!visible && !el.paused) {
          autoPaused = true;
          el.pause();
        }
      },
      { threshold: [0, MIN_VISIBLE] },
    );
    const onPause = () => {
      // O evento chega depois do pause(); se foi o observer, não conta como pausa da pessoa.
      if (autoPaused) autoPaused = false;
      else wanted = false;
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

  const { index, boxes: all } = boxesAt(time);
  const boxes = all.filter(([id]) => !hidden.has(teamOf(id).name));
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
            {/* A quadra 3x3 levada pela homografia para a imagem: piso azul e as linhas pintadas. */}
            {hidden.has(COURT_LAYER) ? null : (
              <>
                <path d={COURT_FLOOR} fill="var(--court)" fillOpacity={0.12} />
                <g fill="none" stroke="#eef3ff" strokeOpacity={0.55} strokeWidth={2.5} strokeLinejoin="round">
                  {COURT_LINES.map((d) => (
                    <path key={d} d={d} />
                  ))}
                </g>
              </>
            )}
            {trails
              ? boxes.map(([id, x1, , x2, y2]) => {
                  const color = teamOf(id).color;
                  return (
                    <g key={id}>
                      <path d={trails.get(id)} fill="none" stroke={color} strokeWidth={5} strokeLinecap="round" strokeLinejoin="round" />
                      <circle cx={(x1 + x2) / 2} cy={y2} r={9} fill={color} stroke="#100c0e" strokeWidth={3} />
                    </g>
                  );
                })
              : boxes.map(([id, x1, y1, x2, y2]) => {
                  const color = teamOf(id).color;
                  return (
                    <g key={id}>
                      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={3} />
                      <g className="hidden sm:block">
                        <rect x={x1 - 1.5} y={y1 - 30} width={28} height={30} fill={color} />
                        <text x={x1 + 12.5} y={y1 - 8} fill="#100c0e" fontSize={22} fontWeight={800} textAnchor="middle">
                          {id}
                        </text>
                      </g>
                    </g>
                  );
                })}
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
        {mode !== "video" ? (
          <div role="group" aria-label="Camadas sobre o vídeo" className="flex flex-wrap items-center gap-2">
            {TEAMS.map((t) => (
              <LayerToggle key={t.name} on={!hidden.has(t.name)} onClick={() => toggle(t.name)}>
                <span className="h-3.5 w-3.5 rounded-sm" style={{ background: t.color }} aria-hidden />
                <span>
                  <span className="font-semibold">{t.name}</span> {t.players[0]} a {t.players[t.players.length - 1]}
                </span>
              </LayerToggle>
            ))}
            <LayerToggle on={!hidden.has(COURT_LAYER)} onClick={() => toggle(COURT_LAYER)}>
              <span className="h-3.5 w-5 rounded-sm border-2 border-chalk/70 bg-court/40" aria-hidden />
              quadra pela homografia
            </LayerToggle>
          </div>
        ) : null}
      </div>
      <figcaption className="mt-3 max-w-2xl text-[0.9375rem] text-mute">
        {mode === "rastro"
          ? "O ponto do pé de cada jogador no último segundo e meio. É esse ponto que a homografia leva para a quadra, em metros."
          : "Seis segundos de verdade do torneio da LPB, com o que o nosso RF-DETR encontrou: os seis jogadores rastreados, numerados de 1 a 6 e com a cor do time. Em azul, a meia quadra 3x3 que a homografia encontra no piso; a quadra do fundo, o banco e a arbitragem ficam de fora."}
      </figcaption>
    </figure>
  );
}

/** Item da legenda que liga e desliga uma camada do desenho. */
function LayerToggle({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      title={on ? "Clique para esconder" : "Clique para mostrar"}
      className={`inline-flex items-center gap-2 rounded-full px-3.5 py-2 text-[0.9375rem] transition-colors ${
        on ? "bg-board-2 text-chalk hover:bg-board-3" : "text-mute line-through opacity-60 hover:opacity-100"
      }`}
    >
      {children}
    </button>
  );
}
