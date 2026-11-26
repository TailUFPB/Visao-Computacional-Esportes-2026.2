import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { DemoNotice } from "@/components/demo-notice";
import { GameExplorer } from "@/components/game-explorer";
import { ShotTimeline } from "@/components/shot-timeline";
import { getGame, getGames } from "@/lib/api";
import { fmt } from "@/lib/format";

export async function generateStaticParams() {
  return (await getGames()).map((g) => ({ slug: g.slug }));
}

export async function generateMetadata(props: PageProps<"/jogos/[slug]">) {
  const { slug } = await props.params;
  const game = await getGame(slug);
  return { title: game?.title ?? "Jogo não encontrado" };
}

export default function GamePage(props: PageProps<"/jogos/[slug]">) {
  return (
    <section className="mx-auto max-w-6xl px-4 pt-6 pb-10 sm:px-6">
      <Link href="/jogos" className="text-mute hover:text-chalk">
        Voltar para os jogos
      </Link>
      <Suspense fallback={<p className="mt-8 text-mute">Carregando jogo…</p>}>
        <GameView params={props.params} />
      </Suspense>
    </section>
  );
}

async function GameView({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const game = await getGame(slug);
  if (!game) notFound();

  return (
    <>
      <header className="mt-6 flex flex-col gap-8 rounded-2xl bg-board-2 px-5 py-7 sm:px-10 sm:py-10 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="flex flex-wrap items-center gap-x-3 gap-y-2 text-mute">
            <span>{game.league ?? "Liga não informada"} · {fmt.date(game.played_at)} · {fmt.duration(game.duration_s)} de vídeo</span>
            <DemoNotice />
          </p>
          <h1 className="display mt-3 max-w-3xl text-5xl sm:text-6xl">{game.title}</h1>
          {game.video_url ? (
            <a href={game.video_url} className="mt-3 inline-block text-cyan hover:underline" rel="noreferrer" target="_blank">
              Assistir ao vídeo da partida
            </a>
          ) : null}
        </div>
        <div className="flex gap-8 sm:gap-12">
          {game.teams.map((t) => (
            <div key={t.key}>
              <p className="flex items-center gap-2 font-semibold">
                <span className="h-3 w-3 rounded-full" style={{ background: t.color ?? "var(--mute)" }} />
                {t.name}
              </p>
              <p className="display mt-1 text-6xl text-chalk sm:text-7xl">{fmt.num(t.distance_m, 0)}</p>
              <p className="text-[0.9375rem] text-mute">metros corridos</p>
            </div>
          ))}
        </div>
      </header>
      <ShotTimeline game={game} />
      <GameExplorer game={game} />
    </>
  );
}
