import Link from "next/link";

import { fmt } from "@/lib/format";
import type { GameSummary } from "@/lib/types";

export function GameCard({ game }: { game: GameSummary }) {
  return (
    <Link
      href={`/jogos/${game.slug}`}
      className="panel group flex flex-col gap-4 p-5 transition-colors hover:border-cyan/60 hover:bg-court/10"
    >
      <div className="flex items-start justify-between gap-4 text-sm text-mute">
        <span>{game.league ?? "Liga não informada"}</span>
        <time dateTime={game.played_at ?? undefined}>{fmt.date(game.played_at)}</time>
      </div>
      <h3 className="text-lg leading-snug font-semibold text-chalk group-hover:text-cyan">{game.title}</h3>
      <dl className="mt-auto grid grid-cols-3 gap-3">
        <Stat label="jogadores" value={String(game.players_count)} />
        <Stat label="arremessos" value={String(game.shots_count)} />
        <Stat label="corridos" value={fmt.meters(game.total_distance_m)} />
      </dl>
    </Link>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dd className="font-display text-3xl leading-none text-cyan">{value}</dd>
      <dt className="mt-1 text-xs text-mute">{label}</dt>
    </div>
  );
}
