import Link from "next/link";
import { Suspense } from "react";

import { GameCard } from "@/components/game-card";
import { CourtDivider, HandArrow, MarkerUnderline, PlayMarks } from "@/components/board-marks";
import { HomographyDemo } from "@/components/homography-demo";
import { LatestScoreboard } from "@/components/latest-scoreboard";
import { LiveFrame } from "@/components/live-frame";
import { MarkerTrail } from "@/components/marker-trail";
import { PipelinePlay } from "@/components/pipeline-play";
import { TeamCourt } from "@/components/team-court";
import { getGames } from "@/lib/api";

export default function Home() {
  return (
    <>
      <section className="mx-auto max-w-6xl px-4 pt-6 pb-16 sm:px-6 sm:pt-10 lg:pb-24">
        <div className="grid items-end gap-8 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
          <h1 className="display rise text-[clamp(3.6rem,8.6vw,7.25rem)] text-chalk">
            O scout que <MarkerUnderline>assiste</MarkerUnderline> ao jogo
          </h1>
          <div className="rise rise-1 lg:pb-3">
            <p className="max-w-lg text-lg text-chalk sm:text-xl">
              O SpotAI tira as estatísticas de cada jogador da Liga Paraibana de Basquete 3x3 direto do vídeo da partida, com visão
              computacional. Ninguém precisa anotar o jogo.
            </p>
            <div className="mt-7 flex flex-wrap gap-3">
              <Link href="/jogos" className="btn btn-primary">
                Ver jogos analisados
              </Link>
              <Link href="/tecnologia" className="btn btn-ghost">
                Como funciona
              </Link>
            </div>
          </div>
        </div>
        <LiveFrame className="rise rise-2 mt-10 sm:mt-12" />
      </section>

      <section aria-labelledby="placar" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <h2 id="placar" className="display text-5xl sm:text-7xl">
          O último jogo, medido
        </h2>
        <p className="mt-4 max-w-2xl text-lg text-mute">
          Isto não é o placar. É o que a IA mediu assistindo ao vídeo: quanto cada time correu e quem se destacou.
        </p>
        <div className="mt-10">
          <Suspense fallback={<p className="text-mute">Carregando o último jogo…</p>}>
            <LatestScoreboard />
          </Suspense>
        </div>
      </section>

      <CourtDivider />

      <section aria-labelledby="homografia" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:items-end">
          <h2 id="homografia" className="display text-5xl sm:text-7xl">
            Arraste o jogador
            <HandArrow className="ml-4 hidden h-[0.8em] w-auto translate-y-[0.35em] lg:inline-block" />
          </h2>
          <p className="max-w-xl text-lg text-chalk">
            A câmera filma a quadra em diagonal. Uma matriz 3×3, a homografia, leva o pé de cada jogador para a quadra vista de cima, em
            metros. É dela que saem todas as medidas.
          </p>
        </div>
        <div className="mt-10">
          <MarkerTrail>
            <HomographyDemo />
          </MarkerTrail>
        </div>
      </section>

      <CourtDivider />

      <section aria-labelledby="como-funciona" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <h2 id="como-funciona" className="display text-5xl sm:text-7xl">
          Do vídeo ao número <PlayMarks className="ml-2" />
        </h2>
        <p className="mt-4 mb-10 max-w-2xl text-lg text-mute">
          Oito etapas automáticas, desenhadas como uma jogada. Passe o mouse ou o foco numa etapa para vê-la na quadra.
        </p>
        <MarkerTrail>
          <PipelinePlay />
        </MarkerTrail>
      </section>

      <CourtDivider />

      <section aria-labelledby="ultimos" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 id="ultimos" className="display text-5xl sm:text-7xl">
            Últimos jogos
          </h2>
          <Link href="/jogos" className="btn btn-ghost">
            Todos os jogos
          </Link>
        </div>
        <div className="mt-10">
          <Suspense fallback={<p className="text-mute">Carregando jogos…</p>}>
            <LatestGames />
          </Suspense>
        </div>
      </section>
      <CourtDivider />

      <section aria-labelledby="equipe" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <h2 id="equipe" className="display text-5xl sm:text-7xl">
          Quem está em quadra
        </h2>
        <p className="mt-4 mb-10 max-w-2xl text-lg text-mute">
          A Diretoria de Visão Computacional da TAIL, escalada na meia quadra. Toque num jogador para ver a ficha.
        </p>
        <TeamCourt />
      </section>
    </>
  );
}

async function LatestGames() {
  const games = (await getGames()).slice(0, 3);
  if (!games.length) {
    return <p className="text-mute">Nenhum jogo publicado ainda.</p>;
  }
  return (
    <div className="space-y-3">
      {games.map((g) => (
        <GameCard key={g.slug} game={g} />
      ))}
    </div>
  );
}
