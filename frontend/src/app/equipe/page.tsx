import type { Metadata } from "next";

import { PlayMarks } from "@/components/board-marks";
import { TeamCourt } from "@/components/team-court";

export const metadata: Metadata = { title: "Equipe" };

export default function TeamPage() {
  return (
    <section className="mx-auto max-w-6xl px-4 pt-8 sm:px-6 sm:pt-12">
      <h1 className="display text-6xl sm:text-8xl">
        Quem está em quadra <PlayMarks className="ml-2" />
      </h1>
      <p className="mt-5 max-w-2xl text-lg text-chalk">
        Diretoria de Visão Computacional da TAIL (UFPB), rotação 2026.2. Cinco em quadra construindo o SpotAI e dois orientadores no banco.
        Toque num jogador para ver a ficha.
      </p>
      <div className="mt-12">
        <TeamCourt />
      </div>
    </section>
  );
}
