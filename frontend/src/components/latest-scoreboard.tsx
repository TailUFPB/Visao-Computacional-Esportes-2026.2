import Link from "next/link";

import { getGame, getGames } from "@/lib/api";
import { fmt } from "@/lib/format";

import { CountUp } from "./count-up";
import { DemoNotice } from "./demo-notice";

/** Placar do último jogo analisado: metros corridos por time e os números da partida. */
export async function LatestScoreboard() {
  const [latest] = await getGames();
  const game = latest ? await getGame(latest.slug) : null;
  if (!game) {
    return <p className="text-mute">Nenhum jogo publicado ainda.</p>;
  }
  const fastest = game.players.reduce((best, p) => (p.max_speed_kmh > best ? p.max_speed_kmh : best), 0);
  const [home, away] = game.teams;

  return (
    <div className="overflow-hidden rounded-2xl bg-board-2">
      {/* Faixa de transmissão: o "scorebug" com data e relógio do vídeo. */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 bg-board-3 px-5 py-3 sm:px-10">
        <span className="display text-2xl">Último jogo</span>
        <span className="text-mute">{fmt.date(game.played_at)}</span>
        <span className="display rounded-md bg-board px-3 py-1.5 text-2xl text-cyan">
          {clock(game.duration_s)}
          <span className="sr-only"> de vídeo analisado</span>
        </span>
        <DemoNotice className="sm:ml-auto" />
      </div>
      <div className="px-5 py-7 sm:px-10 sm:py-10">
        <div className="grid grid-cols-2 items-end gap-6 md:grid-cols-[1fr_auto_1fr]">
          {home ? <TeamScore name={home.name} color={home.color} meters={home.distance_m} /> : null}
          <p className="hidden pb-3 text-center text-mute md:block">
            metros
            <br />
            corridos
          </p>
          {away ? <TeamScore name={away.name} color={away.color} meters={away.distance_m} alignEnd /> : null}
        </div>
        <dl className="mt-8 grid grid-cols-3 gap-6 sm:max-w-2xl">
          <Figure label="arremessos detectados" value={game.shots_count} />
          <Figure label="jogadores rastreados" value={game.players_count} />
          <Figure label="km/h, o pique mais rápido" value={fastest} digits={1} />
        </dl>
        <Link href={`/jogos/${game.slug}`} className="btn btn-primary mt-8">
          Abrir o jogo completo
        </Link>
      </div>
    </div>
  );
}

/** Duração como relógio de placar: 12:34. */
function clock(seconds: number | null) {
  if (seconds == null) return "--:--";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/** Texto escuro ou claro, o que ler melhor sobre a cor do time. */
function inkOn(hex: string) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return "var(--chalk)";
  const n = parseInt(m[1], 16);
  const lum = (0.2126 * (n >> 16) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255;
  return lum > 0.45 ? "#100c0e" : "#eef3ff";
}

function TeamScore({ name, color, meters, alignEnd }: { name: string; color: string | null; meters: number; alignEnd?: boolean }) {
  const valid = color && /^#?[0-9a-f]{6}$/i.test(color);
  return (
    <div className={alignEnd ? "text-right" : ""}>
      <p
        className="display inline-block rounded-md px-3 py-1.5 text-xl sm:text-2xl"
        style={valid ? { background: color, color: inkOn(color) } : { background: "var(--board-3)" }}
      >
        {name}
      </p>
      <p className="display mt-3 text-[clamp(3.5rem,10vw,8rem)] leading-[0.85]">
        <CountUp value={meters} />
        <span className="sr-only"> metros corridos</span>
      </p>
    </div>
  );
}

function Figure({ label, value, digits = 0 }: { label: string; value: number; digits?: number }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-[0.9375rem] text-mute">{label}</dt>
      <dd className="display text-4xl text-cyan sm:text-5xl">
        <CountUp value={value} digits={digits} />
      </dd>
    </div>
  );
}
