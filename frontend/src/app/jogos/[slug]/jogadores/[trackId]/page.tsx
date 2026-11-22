import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { AttributeRadar } from "@/components/attribute-radar";
import { Court } from "@/components/court";
import { PlayerInsights } from "@/components/player-insights";
import { getGame, getGames, getPlayer } from "@/lib/api";
import { ATTRIBUTES, MIN_ACTIVE_S, archetype, computeAttributes, gameAverage, overall, type Attributes } from "@/lib/attributes";
import { fmt, playerName } from "@/lib/format";

export async function generateStaticParams() {
  const games = await getGames();
  const details = await Promise.all(games.map((g) => getGame(g.slug)));
  return details.flatMap((game) =>
    game ? game.players.map((p) => ({ slug: game.slug, trackId: String(p.track_id) })) : [],
  );
}

export async function generateMetadata(props: PageProps<"/jogos/[slug]/jogadores/[trackId]">) {
  const { slug, trackId } = await props.params;
  const id = Number(trackId);
  const player = Number.isInteger(id) ? await getPlayer(slug, id) : null;
  return { title: player ? playerName(player) : "Jogador não encontrado" };
}

export default function PlayerPage(props: PageProps<"/jogos/[slug]/jogadores/[trackId]">) {
  return (
    <section className="mx-auto max-w-6xl px-4 pt-6 pb-10 sm:px-6">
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

  const attributes = computeAttributes(player, game);
  const average = gameAverage(game);
  const teamColor = player.team?.color ?? "var(--mute)";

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
      <Link href={`/jogos/${slug}`} className="text-mute hover:text-chalk">
        Voltar para {game.title}
      </Link>

      <article className="mt-6 rounded-2xl bg-board-2 px-5 py-7 sm:px-10 sm:py-10" aria-labelledby="nome-jogador">
        <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div>
            <p className="flex items-center gap-2 text-mute">
              <span className="h-3 w-3 rounded-full" style={{ background: teamColor }} />
              {player.team?.name ?? "Sem time atribuído"} · ID {player.track_id} no rastreamento
            </p>
            <h1 id="nome-jogador" className="display mt-3 text-6xl sm:text-8xl">
              {playerName(player)}
            </h1>

            <div className="mt-6 flex items-center gap-5">
              <div className="flex h-24 w-24 shrink-0 flex-col items-center justify-center rounded-2xl bg-board-3">
                <span className="display text-6xl text-cyan">{overall(attributes)}</span>
                <span className="text-[0.8125rem] text-mute">geral</span>
              </div>
              <div>
                <p className="text-[0.9375rem] text-mute">Estilo de jogo</p>
                <p className="display text-4xl sm:text-5xl">{archetype(attributes)}</p>
                <p className="text-[0.9375rem] text-mute">média do jogo: {overall(average)}</p>
              </div>
            </div>

            <AttributeList attributes={attributes} />
          </div>

          <AttributeRadar
            attributes={attributes}
            average={average}
            title={`Atributos de ${playerName(player)}`}
            className="mx-auto w-full max-w-md"
          />
        </div>
      </article>

      <p className="mt-4 max-w-3xl text-[0.9375rem] text-mute">
        Atributos de 0 a 99 estimados pelo rastreamento do vídeo (velocidade, movimentação e arremessos detectados), em
        faixas fixas para comparar jogadores de partidas diferentes.
        {player.active_time_s < MIN_ACTIVE_S
          ? " Este ID ficou poucos segundos em quadra e provavelmente é um fragmento do rastreamento."
          : ""}
      </p>

      <dl className="mt-10 grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-3">
        {stats.map(([label, value, unit]) => (
          <div key={label} className="rounded-xl bg-board-2 p-4 sm:p-5">
            <dt className="text-mute">{label}</dt>
            <dd className="mt-1 flex flex-wrap items-baseline gap-x-2">
              <span className="display text-5xl whitespace-nowrap text-cyan sm:text-6xl">{value}</span>
              <span className="text-mute">{unit}</span>
            </dd>
          </div>
        ))}
      </dl>

      <div className="mt-10 grid grid-cols-1 gap-8 md:grid-cols-2">
        <figure>
          <figcaption className="display mb-4 text-3xl sm:text-4xl">Onde passou mais tempo</figcaption>
          <div>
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
          <figcaption className="display mb-4 text-3xl sm:text-4xl">Arremessos</figcaption>
          <div>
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

      <PlayerInsights player={player} game={game} />
    </>
  );
}

function AttributeList({ attributes }: { attributes: Attributes }) {
  return (
    <dl className="mt-8 grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-2">
      {ATTRIBUTES.map(({ key, label, hint }) => {
        const value = attributes[key];
        return (
          <div key={key} title={hint}>
            <div className="flex items-baseline justify-between gap-2">
              <dt>{label}</dt>
              <dd className="display text-3xl text-cyan">{value ?? "—"}</dd>
            </div>
            <div className="mt-1.5 h-2 rounded-full bg-board-3" aria-hidden>
              <div className="h-full rounded-full bg-cyan" style={{ width: `${((value ?? 0) / 99) * 100}%` }} />
            </div>
            <p className="mt-1 text-[0.9375rem] text-mute">{hint}</p>
          </div>
        );
      })}
    </dl>
  );
}
