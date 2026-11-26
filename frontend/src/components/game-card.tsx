import Link from "next/link";

import { getGame } from "@/lib/api";
import { fmt } from "@/lib/format";
import type { GameSummary } from "@/lib/types";

import { Court } from "./court";

/** Uma linha da lista de jogos: a quadra com o mapa de calor, o título e os três números. */
export async function GameCard({ game }: { game: GameSummary }) {
  const detail = await getGame(game.slug);
  return (
    <Link
      href={`/jogos/${game.slug}`}
      className="group grid grid-cols-1 gap-x-6 gap-y-4 rounded-xl bg-board-2 px-5 py-5 transition-colors hover:bg-board-3 sm:px-7 md:grid-cols-[7.5rem_minmax(0,1fr)_auto] md:items-center"
    >
      <Court
        template={game.court_template}
        width={game.court_width_m}
        length={game.court_length_m}
        heatmap={detail?.heatmap}
        title={`Mapa de calor de ${game.title}`}
        className="hidden w-full transition-transform duration-300 group-hover:scale-110 md:block"
      />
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
