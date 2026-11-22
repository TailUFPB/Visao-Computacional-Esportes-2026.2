import Link from "next/link";

import { getGame, getGames } from "@/lib/api";
import { fmt } from "@/lib/format";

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
    <div className="rounded-2xl bg-board-2 px-5 py-7 sm:px-10 sm:py-10">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-mute">
        <span>
          Último jogo · {fmt.date(game.played_at)} · {fmt.duration(game.duration_s)} de vídeo
        </span>
        <DemoNotice />
      </div>
      <div className="mt-6 grid grid-cols-2 items-end gap-6 md:grid-cols-[1fr_auto_1fr]">
        {home ? <TeamScore name={home.name} color={home.color} meters={home.distance_m} /> : null}
        <p className="hidden pb-3 text-center text-mute md:block">
          metros
          <br />
          corridos
        </p>
        {away ? <TeamScore name={away.name} color={away.color} meters={away.distance_m} alignEnd /> : null}
      </div>
      <dl className="mt-8 grid grid-cols-3 gap-6 sm:max-w-2xl">
        <Figure label="arremessos detectados" value={String(game.shots_count)} />
        <Figure label="jogadores rastreados" value={String(game.players_count)} />
        <Figure label="km/h, o pique mais rápido" value={fmt.num(fastest, 1)} />
      </dl>
      <Link href={`/jogos/${game.slug}`} className="btn btn-primary mt-8">
        Abrir o jogo completo
      </Link>
    </div>
  );
}

function TeamScore({ name, color, meters, alignEnd }: { name: string; color: string | null; meters: number; alignEnd?: boolean }) {
  return (
    <div className={alignEnd ? "text-right" : ""}>
      <p className={`flex items-center gap-2 text-lg font-semibold ${alignEnd ? "justify-end" : ""}`}>
        <span className="h-3 w-3 rounded-full" style={{ background: color ?? "var(--mute)" }} aria-hidden />
        {name}
      </p>
      <p className="display mt-1 text-[clamp(3.5rem,10vw,8rem)] leading-[0.85]">
        {fmt.num(meters, 0)}
        <span className="sr-only"> metros corridos</span>
      </p>
    </div>
  );
}

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-[0.9375rem] text-mute">{label}</dt>
      <dd className="display text-4xl text-cyan sm:text-5xl">{value}</dd>
    </div>
  );
}
