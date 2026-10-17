import type { Metadata } from "next";
import { Suspense } from "react";

import { DemoNotice } from "@/components/demo-notice";
import { GameCard } from "@/components/game-card";
import { getGames } from "@/lib/api";

export const metadata: Metadata = { title: "Jogos" };

export default function GamesPage() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <h1 className="brush-title text-4xl sm:text-6xl">Jogos</h1>
      <p className="mt-4 max-w-2xl text-mute">
        Partidas processadas pelo pipeline. Abra um jogo para ver as estatísticas de cada jogador, os mapas de calor e
        os arremessos.
      </p>
      <div className="mt-8 space-y-6">
        <DemoNotice />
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
      <p className="panel p-6 text-mute">
        Nenhum jogo publicado ainda. Processe um vídeo com <code className="text-cyan">backend/ai/main_3x3.py</code> e
        envie com <code className="text-cyan">scripts/publish_results.py</code>.
      </p>
    );
  }
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {games.map((g) => (
        <GameCard key={g.slug} game={g} />
      ))}
    </div>
  );
}
