import Link from "next/link";

import { ErasedPlay } from "./board-marks";

const REPO = "https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2";

export function SiteFooter() {
  return (
    <footer className="relative mt-24 overflow-hidden bg-board-2 sm:mt-32">
      <ErasedPlay className="pointer-events-none absolute top-6 right-[-2rem] hidden h-64 w-auto opacity-[0.07] md:block lg:right-10" />
      <div className="relative mx-auto max-w-6xl px-4 pt-12 pb-10 sm:px-6 sm:pt-16">
        <p className="display text-[clamp(4.5rem,17vw,12rem)] leading-[0.85] text-chalk" aria-hidden>
          SpotAI
        </p>
        <div className="mt-6 flex flex-col gap-4 text-mute sm:flex-row sm:items-end sm:justify-between">
          <p className="max-w-xl">
            Um projeto da Diretoria de Visão Computacional da TAIL (UFPB), feito para a Liga Paraibana de Basquete 3x3.
          </p>
          <div className="flex flex-wrap gap-x-6 gap-y-2">
            <Link href={REPO} className="text-chalk hover:text-cyan">
              Código no GitHub
            </Link>
            <Link href={`${REPO}/tree/main/libs/homography`} className="text-chalk hover:text-cyan">
              Biblioteca de homografia
            </Link>
          </div>
        </div>
      </div>
    </footer>
  );
}
