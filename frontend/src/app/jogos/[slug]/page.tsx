import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { GameExplorer } from "@/components/game-explorer";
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
    <section className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <Link href="/jogos" className="text-sm text-mute hover:text-chalk">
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
      <header className="mt-6 flex flex-col gap-6 border-b border-line/60 pb-8 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-sm text-mute">
            {game.league ?? "Liga não informada"} · {fmt.date(game.played_at)} · {fmt.duration(game.duration_s)} de vídeo
          </p>
          <h1 className="mt-2 text-2xl font-semibold sm:text-4xl">{game.title}</h1>
          {game.video_url ? (
            <a href={game.video_url} className="mt-3 inline-block text-cyan hover:underline" rel="noreferrer" target="_blank">
              Assistir ao vídeo da partida
            </a>
          ) : null}
        </div>
        <div className="flex gap-6 sm:gap-8">
          {game.teams.map((t) => (
            <div key={t.key}>
              <p className="flex items-center gap-2 text-sm text-mute">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: t.color ?? "var(--mute)" }} />
                {t.name}
              </p>
              <p className="font-display text-4xl leading-none text-chalk sm:text-5xl">{fmt.num(t.distance_m, 0)}</p>
              <p className="text-xs text-mute">metros corridos</p>
            </div>
          ))}
        </div>
      </header>
      <GameExplorer game={game} />
    </>
  );
}
