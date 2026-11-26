import { PlayMarks } from "@/components/board-marks";
import type { Metadata } from "next";
import { Suspense } from "react";

import { DemoNotice } from "@/components/demo-notice";
import { GameCard } from "@/components/game-card";
import { getGames } from "@/lib/api";

export const metadata: Metadata = { title: "Jogos" };

export default function GamesPage() {
  return (
    <section className="mx-auto max-w-6xl px-4 pt-8 pb-10 sm:px-6 sm:pt-12">
      <h1 className="display text-6xl sm:text-8xl">
        Jogos analisados <PlayMarks className="ml-2" />
      </h1>
      <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-3">
        <p className="max-w-2xl text-lg text-mute">
          Partidas processadas pelo SpotAI. Abra um jogo para ver as estatísticas de cada jogador, os mapas de calor e os arremessos.
        </p>
        <DemoNotice />
      </div>
      <div className="mt-10">
        <Suspense fallback={<p className="text-mute">Carregando jogos…</p>}>
          <GameList />
        </Suspense>
      </div>
    </section>
  );
}

async function GameList() {
  const games = await getGames();
  if (!games.length) {
    return (
      <p className="rounded-xl bg-board-2 p-6 text-mute">
        Nenhum jogo publicado ainda. Assim que a equipe processar a primeira partida, ela aparece aqui.
      </p>
    );
  }
  return (
    <div className="space-y-3">
      {games.map((g) => (
        <GameCard key={g.slug} game={g} />
      ))}
    </div>
  );
}
