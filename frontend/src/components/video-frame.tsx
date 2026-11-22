import Image from "next/image";

// Saída real do detector da equipe (backend/ai/models/detector/rfdetr-m-basketball.pth, resolução 576)
// sobre o quadro 15:00 do vídeo bruto do torneio 3x3 da LPB (Dynamite x Desportivo), 1280×720.
// Só a classe "player" com confiança ≥ 0,75. Banco e quadra vizinha também aparecem: o filtro de quadra
// é que tira essas caixas depois, por isso elas ficam aqui.
const W = 1280;
const H = 720;
const BOXES: [number, number, number, number, number][] = [
  [435, 330, 511, 527, 0.95],
  [95, 383, 158, 595, 0.93],
  [874, 296, 959, 482, 0.93],
  [659, 278, 724, 376, 0.9],
  [929, 295, 1000, 449, 0.85],
  [268, 308, 314, 429, 0.85],
  [220, 322, 289, 410, 0.84],
  [396, 305, 445, 383, 0.84],
  [626, 253, 671, 369, 0.81],
  [52, 267, 91, 375, 0.79],
  [353, 308, 408, 373, 0.75],
];

const conf = (v: number) => v.toFixed(2).replace(".", ",");

export function VideoFrame({ className }: { className?: string }) {
  return (
    <figure className={className}>
      <div className="relative overflow-hidden rounded-lg bg-board-2">
        <Image
          src="/jogo/quadro-lpb.jpg"
          alt="Quadro do vídeo de um jogo do torneio 3x3 da Liga Paraibana: jogadores de laranja e de preto em quadra, com o placar Dynamite 4 x 3 Desportivo"
          width={W}
          height={H}
          priority
          sizes="(min-width: 1152px) 1104px, 100vw"
          className="block h-auto w-full"
        />
        <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full" aria-hidden>
          {BOXES.map(([x1, y1, x2, y2, c], i) => (
            <g key={i} className="box-in" style={{ animationDelay: `${0.4 + i * 0.07}s` }}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#1ec8ff" strokeWidth={3} />
              <rect x={x1} y={y1 - 26} width={58} height={26} fill="#1ec8ff" />
              <text x={x1 + 7} y={y1 - 7} fill="#100c0e" fontSize={18} fontWeight={700}>
                {conf(c)}
              </text>
            </g>
          ))}
        </svg>
      </div>
      <figcaption className="mt-3 max-w-xl text-[0.9375rem] text-mute">
        Um quadro de verdade do torneio da LPB com as caixas que o nosso RF-DETR encontrou e a confiança de cada uma.
        Banco e quadra ao lado também entram: o filtro de quadra tira essas caixas depois.
      </figcaption>
    </figure>
  );
}
