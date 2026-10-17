import type { Metadata } from "next";

export const metadata: Metadata = { title: "Equipe" };

// Posições na quadra como no slide "Time" do kickoff (coordenadas do SVG 0-100 x 0-110).
const COURT_PLAYERS = [
  { name: "Thiago Lorhan", x: 50, y: 22 },
  { name: "João Vitor Chaves", x: 18, y: 36 },
  { name: "João Vitor Sampaio", x: 82, y: 34 },
  { name: "Marco Filho", x: 30, y: 80 },
  { name: "Pedro Veloso", x: 72, y: 80 },
];
const BENCH = ["Carlos Vitor", "Sarah Calixto"];

const initials = (name: string) =>
  name
    .split(" ")
    .filter((w) => w.length > 2)
    .slice(0, 2)
    .map((w) => w[0])
    .join("");

export default function TeamPage() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <h1 className="brush-title text-4xl sm:text-6xl">Time</h1>
      <p className="mt-4 max-w-2xl text-mute">
        Diretoria de Visão Computacional da TAIL (UFPB), rotação 2026.2.
      </p>

      <div className="mt-10 grid items-start gap-6 lg:grid-cols-[minmax(0,2.2fr)_minmax(0,1fr)]">
        <div className="relative mx-auto aspect-[100/110] w-full max-w-xl rounded-sm border-4 border-chalk/90">
          <svg viewBox="0 0 100 110" className="absolute inset-0 h-full w-full" aria-hidden>
            <g fill="none" stroke="#eef3ff" strokeOpacity={0.9} strokeWidth={0.8}>
              <path d="M38,0 A12,12 0 0 0 62,0" />
              <path d="M8,110 V96 A42,42 0 0 1 92,96 V110" />
              <rect x={38} y={68} width={24} height={42} />
              <circle cx={50} cy={68} r={12} />
              <line x1={42} y1={104} x2={58} y2={104} />
              <circle cx={50} cy={99} r={3.5} />
            </g>
            <circle cx={50} cy={4} r={7} fill="#1ec8ff" opacity={0.35} />
          </svg>
          <ul>
            {COURT_PLAYERS.map((p) => (
              <li
                key={p.name}
                className="absolute flex -translate-x-1/2 -translate-y-1/2 flex-col items-center text-center"
                style={{ left: `${p.x}%`, top: `${(p.y / 110) * 100}%` }}
              >
                <Avatar name={p.name} />
                <span className="mt-1 max-w-[7rem] text-xs font-semibold sm:text-sm">{p.name}</span>
              </li>
            ))}
          </ul>
        </div>

        <ul className="mx-auto flex w-full max-w-xs flex-row justify-around gap-6 rounded-xl border-2 border-dashed border-chalk/70 p-6 lg:flex-col lg:items-center">
          {BENCH.map((name) => (
            <li key={name} className="flex flex-col items-center text-center">
              <Avatar name={name} />
              <span className="mt-2 text-sm font-semibold">{name}</span>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function Avatar({ name }: { name: string }) {
  return (
    <span className="grid h-12 w-12 place-items-center rounded-full border-2 border-court bg-night font-display text-xl text-cyan shadow-[0_0_18px_rgba(37,99,235,0.45)] sm:h-16 sm:w-16 sm:text-2xl">
      {initials(name)}
    </span>
  );
}
