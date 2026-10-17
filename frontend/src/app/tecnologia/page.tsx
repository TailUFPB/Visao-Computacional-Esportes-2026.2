import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Como funciona" };

const REPO = "https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2";

const LAYERS = [
  {
    name: "IA",
    where: "PC com GPU da equipe",
    path: "backend/ai",
    text: "Lê o vídeo, detecta e rastreia os jogadores, projeta na quadra, separa os times e calcula as estatísticas. Gera um results.json por jogo.",
  },
  {
    name: "API",
    where: "Vercel (função Python)",
    path: "backend/api",
    text: "FastAPI leve, sem modelos. Recebe o results.json com um token e serve os jogos para o site.",
  },
  {
    name: "Banco",
    where: "Supabase (Postgres)",
    path: "supabase/",
    text: "Guarda jogos, times, jogadores e arremessos. Qualquer pessoa lê; só a API escreve.",
  },
  {
    name: "Site",
    where: "Vercel (Next.js)",
    path: "frontend",
    text: "O que você está vendo: lista de jogos, estatísticas, mapas de calor e shotmap.",
  },
];

const DECISIONS = [
  ["Calibração manual por vídeo", "A câmera é fixa e o detector de quadra do 5x5 não generalizou para o 3x3."],
  ["Calibração com linhas e arcos, não só pontos", "Resolve os cantos da quadra cortados pelo ângulo da câmera."],
  ["Quadra oficial FIBA 3x3 como referência", "Garante as medidas em metros reais."],
  ["Times pela cor dos uniformes", "Os uniformes mudam de jogo para jogo; não precisa treinar modelo novo."],
  ["Filtro espacial pela posição na quadra", "Exclui banco, torcida e aquecimento na outra metade."],
  ["IA roda fora da nuvem", "Sem GPU gratuita na Vercel; processar local e publicar só o resultado mantém o custo em zero."],
];

export default function TechnologyPage() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <h1 className="brush-title text-4xl sm:text-6xl">Como funciona</h1>
      <p className="mt-4 max-w-2xl text-lg text-mute">
        O projeto é dividido em quatro partes independentes. A parte pesada (a IA) roda uma vez por jogo; o resto é leve
        e fica no ar de graça.
      </p>

      <ol className="mt-10 grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-4" aria-label="Caminho de um vídeo até o site">
        {LAYERS.map((l, i) => (
          <li key={l.name} className="panel relative p-4 sm:p-5">
            <p className="font-display text-3xl text-cyan sm:text-4xl">{l.name}</p>
            <p className="text-sm text-chalk/80">{l.where}</p>
            <p className="mt-3 text-sm leading-relaxed text-mute">{l.text}</p>
            <code className="mt-4 block break-all text-xs text-cyan/80">{l.path}</code>
            {i < LAYERS.length - 1 ? (
              <span aria-hidden className="absolute top-1/2 -right-3 hidden text-cyan md:block">
                ➜
              </span>
            ) : null}
          </li>
        ))}
      </ol>

      <section className="mt-16 grid grid-cols-1 items-center gap-10 sm:mt-20 lg:grid-cols-2">
        <div>
          <h2 className="brush-title text-3xl sm:text-5xl">Homografia</h2>
          <p className="mt-4 leading-relaxed text-chalk/90">
            O piso da quadra é um plano. Qualquer imagem de um plano se liga à vista de cima dele por uma matriz 3×3, a
            homografia. Com ela, o ponto onde o pé do jogador toca o chão vira uma posição em metros, e daí saem
            distância, velocidade e mapas de calor.
          </p>
          <p className="mt-4 leading-relaxed text-mute">
            A equipe testou quatro formas de calcular essa matriz. A escolhida usa pontos, linhas e arcos da quadra e
            errou em média 5 a 7 cm em pontos de conferência. Tudo virou uma biblioteca aberta, independente do resto do
            projeto, que serve para qualquer esporte de quadra.
          </p>
          <Link href={`${REPO}/tree/main/libs/homography`} className="mt-6 inline-block text-cyan hover:underline">
            Ler a documentação da biblioteca court-homography
          </Link>
        </div>
        <HomographyFigure />
      </section>

      <section className="mt-16 sm:mt-20">
        <h2 className="brush-title text-3xl sm:text-5xl">Principais decisões</h2>
        <dl className="panel mt-8 divide-y divide-line/50 md:hidden">
          {DECISIONS.map(([d, why]) => (
            <div key={d} className="p-4">
              <dt className="font-semibold">{d}</dt>
              <dd className="mt-1 text-sm leading-relaxed text-mute">{why}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-8 hidden overflow-x-auto rounded-xl border border-line md:block">
          <table className="w-full text-left">
            <thead className="bg-court/10 text-cyan">
              <tr>
                <th scope="col" className="px-4 py-3">Decisão</th>
                <th scope="col" className="px-4 py-3">Por quê</th>
              </tr>
            </thead>
            <tbody>
              {DECISIONS.map(([d, why]) => (
                <tr key={d} className="border-t border-line/50">
                  <td className="px-4 py-3">{d}</td>
                  <td className="px-4 py-3 text-mute">{why}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

/** Mesma meia quadra vista pela câmera (trapézio) e de cima (retângulo). */
function HomographyFigure() {
  const camera = "40,190 300,190 250,70 95,70";
  return (
    <figure className="panel p-5">
      <svg viewBox="0 0 560 235" className="w-full" role="img" aria-label="A quadra vista pela câmera em perspectiva é transformada na quadra vista de cima">
        <polygon points={camera} fill="#0b1530" stroke="#eef3ff" strokeWidth={2} />
        <polygon points="122,190 218,190 205,130 135,130" fill="none" stroke="#eef3ff" strokeOpacity={0.7} strokeWidth={1.5} />
        <circle cx={150} cy={160} r={6} fill="#1ec8ff" />
        <text x={170} y={220} fill="#9aa6bd" fontSize={17} textAnchor="middle">imagem da câmera</text>
        <text x={360} y={125} fill="#1ec8ff" fontSize={22} textAnchor="middle" fontFamily="var(--font-display)">H</text>
        <path d="M325 135 H395" stroke="#1ec8ff" strokeWidth={2} markerEnd="url(#arrow)" />
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX={8} refY={5} markerWidth={6} markerHeight={6} orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#1ec8ff" />
          </marker>
        </defs>
        <rect x={420} y={40} width={120} height={150} fill="#0b1530" stroke="#eef3ff" strokeWidth={2} />
        <rect x={459} y={128} width={42} height={62} fill="none" stroke="#eef3ff" strokeOpacity={0.7} strokeWidth={1.5} />
        <circle cx={468} cy={160} r={6} fill="#1ec8ff" />
        <text x={480} y={220} fill="#9aa6bd" fontSize={17} textAnchor="middle">quadra em metros</text>
      </svg>
      <figcaption className="mt-2 text-sm text-mute">
        O mesmo jogador (ponto ciano) antes e depois da homografia.
      </figcaption>
    </figure>
  );
}
