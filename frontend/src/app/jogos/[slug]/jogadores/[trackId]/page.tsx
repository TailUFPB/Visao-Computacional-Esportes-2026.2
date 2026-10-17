import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { Court } from "@/components/court";
import { getGame, getGames, getPlayer } from "@/lib/api";
import { fmt, playerName } from "@/lib/format";

export async function generateStaticParams() {
  const games = await getGames();
  const details = await Promise.all(games.map((g) => getGame(g.slug)));
  return details.flatMap((game) =>
    game ? game.players.map((p) => ({ slug: game.slug, trackId: String(p.track_id) })) : [],
  );
}

export default function PlayerPage(props: PageProps<"/jogos/[slug]/jogadores/[trackId]">) {
  return (
    <section className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <Suspense fallback={<p className="text-mute">Carregando jogador…</p>}>
        <PlayerView params={props.params} />
      </Suspense>
    </section>
  );
}

async function PlayerView({ params }: { params: Promise<{ slug: string; trackId: string }> }) {
  const { slug, trackId } = await params;
  const id = Number(trackId);
  const [player, game] = Number.isInteger(id) ? await Promise.all([getPlayer(slug, id), getGame(slug)]) : [null, null];
  if (!player || !game) notFound();

  const stats = [
    ["Distância", fmt.num(player.distance_m, 0), "metros"],
    ["Velocidade máxima", fmt.num(player.max_speed_kmh, 1), "km/h"],
    ["Velocidade média", fmt.num(player.avg_speed_kmh, 1), "km/h"],
    ["Área de movimentação", fmt.num(player.area_m2, 0), "m²"],
    ["Tempo em quadra", fmt.duration(player.active_time_s), ""],
    ["Arremessos", String(player.shots.length), "detectados"],
  ];

  return (
    <>
      <Link href={`/jogos/${slug}`} className="text-sm text-mute hover:text-chalk">
        Voltar para {game.title}
      </Link>
      <h1 className="mt-6 text-3xl font-semibold sm:text-4xl">{playerName(player)}</h1>
      <p className="mt-2 flex items-center gap-2 text-mute">
        <span className="h-2.5 w-2.5 rounded-full" style={{ background: player.team?.color ?? "var(--mute)" }} />
        {player.team?.name ?? "Sem time atribuído"} · ID {player.track_id} no rastreamento
      </p>

      <dl className="mt-8 grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-3">
        {stats.map(([label, value, unit]) => (
          <div key={label} className="panel p-4 sm:p-5">
            <dt className="text-sm text-mute">{label}</dt>
            <dd className="mt-1 flex flex-wrap items-baseline gap-x-2">
              <span className="font-display text-4xl leading-none whitespace-nowrap text-cyan sm:text-5xl">{value}</span>
              <span className="text-sm text-mute">{unit}</span>
            </dd>
          </div>
        ))}
      </dl>

      <div className="mt-10 grid grid-cols-1 gap-8 md:grid-cols-2">
        <figure>
          <figcaption className="mb-3 font-semibold">Onde passou mais tempo</figcaption>
          <div className="panel p-3">
            <Court
              template={game.court_template}
              width={game.court_width_m}
              length={game.court_length_m}
              heatmap={player.heatmap}
              title={`Mapa de calor de ${playerName(player)}`}
              className="w-full"
            />
          </div>
        </figure>
        <figure>
          <figcaption className="mb-3 font-semibold">Arremessos</figcaption>
          <div className="panel p-3">
            <Court
              template={game.court_template}
              width={game.court_width_m}
              length={game.court_length_m}
              shots={player.shots}
              title={`Arremessos de ${playerName(player)}`}
              className="w-full"
            />
          </div>
        </figure>
      </div>
    </>
  );
}
