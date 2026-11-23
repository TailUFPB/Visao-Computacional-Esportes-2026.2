import { PlayMarks } from "@/components/board-marks";
import type { Metadata } from "next";
import Image from "next/image";

import { Court } from "@/components/court";

export const metadata: Metadata = { title: "Equipe" };

// Escalação em metros na meia quadra (x ao longo da linha de fundo, y a partir dela), como no slide "Time" do kickoff.
// Fotos em public/equipe/, recortadas em círculo a partir do slide.
const COURT_PLAYERS = [
  { name: "Thiago Lorhan", photo: "thiago", x: 7.5, y: 8.8 },
  { name: "João Vitor Chaves", photo: "joao-chaves", x: 2.8, y: 7.4 },
  { name: "João Vitor Sampaio", photo: "joao-sampaio", x: 12.2, y: 7.6 },
  { name: "Marco Filho", photo: "marco", x: 4.6, y: 3.0 },
  { name: "Pedro Veloso", photo: "pedro", x: 10.6, y: 3.0 },
];
const BENCH = [
  { name: "Carlos Vitor", photo: "carlos" },
  { name: "Sarah Calixto", photo: "sarah" },
];

const MARGIN = 0.6;
const W = 15 + 2 * MARGIN;
const L = 11 + 2 * MARGIN;
// Posição em % da caixa do SVG da quadra (viewBox com margem de 0,6 m e fundo embaixo).
const left = (x: number) => `${((x + MARGIN) / W) * 100}%`;
const top = (y: number) => `${((11 - y + MARGIN) / L) * 100}%`;

export default function TeamPage() {
  return (
    <section className="mx-auto max-w-6xl px-4 pt-8 sm:px-6 sm:pt-12">
      <h1 className="display text-6xl sm:text-8xl">
        Quem está em quadra <PlayMarks className="ml-2" />
      </h1>
      <p className="mt-5 max-w-2xl text-lg text-chalk">
        Diretoria de Visão Computacional da TAIL (UFPB), rotação 2026.2. Cinco em quadra construindo o SpotAI e dois orientadores no banco.
      </p>

      <div className="mt-12 grid items-start gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,1fr)]">
        <div className="relative">
          <Court title="Meia quadra com a equipe escalada" className="block w-full" />
          <ul>
            {COURT_PLAYERS.map((p) => (
              <li
                key={p.name}
                className="absolute flex -translate-x-1/2 -translate-y-1/2 flex-col items-center text-center"
                style={{ left: left(p.x), top: top(p.y) }}
              >
                <Avatar name={p.name} photo={p.photo} />
                <span className="mt-1.5 max-w-[6.5rem] rounded-md bg-board/80 px-1.5 text-[0.8125rem] leading-tight font-semibold sm:max-w-none sm:text-base">
                  {p.name}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-2xl bg-board-2 p-6">
          <h2 className="display text-4xl">No banco</h2>
          <p className="mt-1 text-mute">Orientação do projeto</p>
          <ul className="mt-6 flex flex-row flex-wrap gap-6 lg:flex-col">
            {BENCH.map((p) => (
              <li key={p.name} className="flex items-center gap-4">
                <Avatar name={p.name} photo={p.photo} />
                <span className="font-semibold">{p.name}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}

function Avatar({ name, photo }: { name: string; photo: string }) {
  return (
    <Image
      src={`/equipe/${photo}.png`}
      alt={name}
      width={160}
      height={160}
      className="h-14 w-14 rounded-full bg-board-3 object-cover ring-3 ring-cyan sm:h-24 sm:w-24"
    />
  );
}
