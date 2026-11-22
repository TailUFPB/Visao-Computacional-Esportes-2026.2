import Link from "next/link";

import { fmt } from "@/lib/format";
import type { GameSummary } from "@/lib/types";

/** Uma linha da lista de jogos: título grande à esquerda, os três números à direita. */
export function GameCard({ game }: { game: GameSummary }) {
  return (
    <Link
      href={`/jogos/${game.slug}`}
      className="group grid grid-cols-1 gap-4 rounded-xl bg-board-2 px-5 py-5 transition-colors hover:bg-board-3 sm:px-7 md:grid-cols-[minmax(0,1fr)_auto] md:items-center"
    >
      <div className="min-w-0">
        <p className="text-[0.9375rem] text-mute">
          {game.league ?? "Liga não informada"} · <time dateTime={game.played_at ?? undefined}>{fmt.date(game.played_at)}</time>
        </p>
        <h3 className="display mt-1 text-3xl text-chalk transition-colors group-hover:text-cyan lg:text-4xl">{game.title}</h3>
      </div>
      <dl className="grid grid-cols-3 gap-6 sm:gap-10">
        <Stat label="jogadores" value={String(game.players_count)} />
        <Stat label="arremessos" value={String(game.shots_count)} />
        <Stat label="corridos" value={fmt.meters(game.total_distance_m)} />
      </dl>
    </Link>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-[0.9375rem] text-mute">{label}</dt>
      <dd className="display text-3xl whitespace-nowrap text-cyan sm:text-4xl">{value}</dd>
    </div>
  );
}
