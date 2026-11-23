"use client";

import Image from "next/image";
import { useState } from "react";

import { Court } from "./court";

// Escalação em metros na meia quadra (x ao longo da linha de fundo, y a partir dela), como no slide "Time" do kickoff.
// Fotos em public/equipe/. Número de camisa e posição seguem o lugar de cada um na quadra.
const PLAYERS = [
  { name: "Thiago Lorhan", photo: "thiago", number: 1, position: "Armador", x: 7.5, y: 8.8 },
  { name: "João Vitor Chaves", photo: "joao-chaves", number: 2, position: "Ala", x: 2.8, y: 7.4 },
  { name: "João Vitor Sampaio", photo: "joao-sampaio", number: 3, position: "Ala", x: 12.2, y: 7.6 },
  { name: "Marco Filho", photo: "marco", number: 4, position: "Pivô", x: 4.6, y: 3.0 },
  { name: "Pedro Veloso", photo: "pedro", number: 5, position: "Pivô", x: 10.6, y: 3.0 },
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

/** A equipe escalada na quadra. Tocar num jogador abre a ficha dele ao lado. */
export function TeamCourt() {
  const [selected, setSelected] = useState(0);
  const player = PLAYERS[selected];

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,1fr)]">
      <div className="relative">
        <Court title="Meia quadra com a equipe escalada" className="block w-full" />
        <ul>
          {PLAYERS.map((p, i) => {
            const on = i === selected;
            return (
              <li key={p.name} className="absolute -translate-x-1/2 -translate-y-1/2" style={{ left: left(p.x), top: top(p.y) }}>
                <button
                  type="button"
                  aria-pressed={on}
                  onClick={() => setSelected(i)}
                  onMouseEnter={() => setSelected(i)}
                  className="group flex flex-col items-center text-center"
                >
                  <span className="relative block">
                    <Image
                      src={`/equipe/${p.photo}.png`}
                      alt=""
                      width={160}
                      height={160}
                      className={`h-14 w-14 rounded-full bg-board-3 object-cover ring-3 transition-transform duration-200 group-hover:scale-110 sm:h-24 sm:w-24 ${
                        on ? "scale-110 ring-red" : "ring-cyan"
                      }`}
                    />
                    <span
                      className={`display absolute -right-1 -bottom-1 flex h-6 w-6 items-center justify-center rounded-full text-base sm:h-9 sm:w-9 sm:text-2xl ${
                        on ? "bg-red text-board" : "bg-cyan text-board"
                      }`}
                      aria-hidden
                    >
                      {p.number}
                    </span>
                  </span>
                  <span className="mt-1.5 max-w-[6.5rem] rounded-md bg-board/80 px-1.5 text-[0.8125rem] leading-tight font-semibold sm:max-w-none sm:text-base">
                    {p.name}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1">
        <div className="rounded-2xl bg-board-2 p-6" aria-live="polite">
          <p className="display text-[5.5rem] leading-[0.8] text-red">{player.number}</p>
          <p className="display mt-3 text-4xl">{player.name}</p>
          <p className="mt-1 text-mute">{player.position} · em quadra</p>
        </div>
        <div className="rounded-2xl bg-board-2 p-6">
          <h3 className="display text-3xl">No banco</h3>
          <p className="mt-1 text-mute">Orientação do projeto</p>
          <ul className="mt-5 flex flex-col gap-4">
            {BENCH.map((p) => (
              <li key={p.name} className="flex items-center gap-4">
                <Image
                  src={`/equipe/${p.photo}.png`}
                  alt=""
                  width={160}
                  height={160}
                  className="h-14 w-14 rounded-full bg-board-3 object-cover ring-3 ring-cyan"
                />
                <span className="font-semibold">{p.name}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
