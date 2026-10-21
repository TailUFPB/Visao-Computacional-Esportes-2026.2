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
      <Link href={`/jogos/${slug}`} className="text-sm text-mute hover:text-chalk">
        Voltar para {game.title}
      </Link>

      <article
        className="panel relative mt-6 overflow-hidden border-l-4 p-5 sm:p-8"
        style={{ borderLeftColor: teamColor }}
        aria-labelledby="nome-jogador"
      >
        <div
          className="pointer-events-none absolute -top-24 -right-24 h-72 w-72 rounded-full opacity-20 blur-3xl"
          style={{ background: teamColor }}
          aria-hidden
        />
        <div className="relative grid grid-cols-1 items-center gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div>
            <p className="flex items-center gap-2 text-sm text-mute">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: teamColor }} />
              {player.team?.name ?? "Sem time atribuído"} · ID {player.track_id} no rastreamento
            </p>
            <h1 id="nome-jogador" className="brush-title mt-4 text-4xl sm:text-5xl">
              {playerName(player)}
            </h1>

            <div className="mt-6 flex items-center gap-5">
              <div className="flex h-24 w-24 shrink-0 flex-col items-center justify-center rounded-2xl border border-cyan/50 bg-cyan/10">
                <span className="font-display text-6xl leading-none text-cyan">{overall(attributes)}</span>
                <span className="spaced text-[0.6rem] text-mute">GERAL</span>
              </div>
              <div>
                <p className="text-xs text-mute">Estilo de jogo</p>
                <p className="font-display text-3xl leading-tight tracking-wide sm:text-4xl">{archetype(attributes)}</p>
                <p className="text-xs text-mute">média do jogo: {overall(average)}</p>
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

      <p className="mt-3 text-xs text-mute">
        Atributos de 0 a 99 estimados pelo rastreamento do vídeo (velocidade, movimentação e arremessos detectados), em
        faixas fixas para comparar jogadores de partidas diferentes.
        {player.active_time_s < MIN_ACTIVE_S
          ? " Este ID ficou poucos segundos em quadra e provavelmente é um fragmento do rastreamento."
          : ""}
      </p>

      <dl className="mt-10 grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-3">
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
              <dt className="text-sm">{label}</dt>
              <dd className="font-display text-2xl leading-none tabular-nums text-cyan">{value ?? "—"}</dd>
            </div>
            <div className="mt-1 h-1.5 rounded-full bg-court/15" aria-hidden>
              <div className="h-full rounded-full bg-gradient-to-r from-court to-cyan" style={{ width: `${((value ?? 0) / 99) * 100}%` }} />
            </div>
            <p className="mt-1 text-xs text-mute">{hint}</p>
          </div>
        );
      })}
    </dl>
  );
}
