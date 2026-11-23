import { PlayMarks } from "@/components/board-marks";
import type { Metadata } from "next";
import Link from "next/link";

import { MarkerTrail } from "@/components/marker-trail";
import { HomographyDemo } from "@/components/homography-demo";
import { PipelinePlay } from "@/components/pipeline-play";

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
    where: "Vercel, função Python",
    path: "backend/api",
    text: "FastAPI leve, sem modelos. Recebe o results.json com um token e serve os jogos para o site.",
  },
  {
    name: "Banco",
    where: "Supabase, Postgres",
    path: "supabase/",
    text: "Guarda jogos, times, jogadores e arremessos. Qualquer pessoa lê; só a API escreve.",
  },
  {
    name: "Site",
    where: "Vercel, Next.js",
    path: "frontend",
    text: "O que você está vendo: lista de jogos, estatísticas, mapas de calor e arremessos.",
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
    <div className="mx-auto max-w-6xl px-4 pt-8 sm:px-6 sm:pt-12">
      <h1 className="display text-6xl sm:text-8xl">
        Como funciona <PlayMarks className="ml-2" />
      </h1>
      <p className="mt-5 max-w-2xl text-lg text-chalk">
        O projeto tem quatro partes independentes. A parte pesada, a IA, roda uma vez por jogo na máquina da equipe; o resto é leve e fica
        no ar de graça.
      </p>

      <ol className="mt-12 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="Caminho de um vídeo até o site">
        {LAYERS.map((l, i) => (
          <li key={l.name} className={`rounded-2xl p-6 ${i % 2 ? "bg-board-3" : "bg-board-2"}`}>
            <p className="flex items-baseline justify-between gap-3">
              <span className="display text-5xl text-cyan">{l.name}</span>
              {i < LAYERS.length - 1 ? (
                <svg viewBox="0 0 24 12" className="hidden h-3 w-6 text-mute lg:block" aria-hidden>
                  <path
                    d="M0 6h20M15 1l6 5-6 5"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={2}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              ) : null}
            </p>
            <p className="mt-1 font-semibold">{l.where}</p>
            <p className="mt-3 text-mute">{l.text}</p>
            <code className="mt-4 block text-[0.9375rem] break-all text-chalk/80">{l.path}</code>
          </li>
        ))}
      </ol>

      <section aria-labelledby="etapas" className="mt-24 sm:mt-32">
        <h2 id="etapas" className="display mb-10 text-5xl sm:text-7xl">
          As oito etapas da IA
        </h2>
        <MarkerTrail>
          <PipelinePlay />
        </MarkerTrail>
      </section>

      <section aria-labelledby="homografia" className="mt-24 sm:mt-32">
        <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <h2 id="homografia" className="display text-5xl sm:text-7xl">
            Homografia
          </h2>
          <div className="space-y-4 text-lg">
            <p>
              O piso da quadra é um plano. Qualquer imagem de um plano se liga à vista de cima dele por uma matriz 3×3, a homografia. Com
              ela, o ponto onde o pé do jogador toca o chão vira uma posição em metros, e daí saem distância, velocidade e mapas de calor.
            </p>
            <p className="text-mute">
              A equipe testou quatro formas de calcular essa matriz. A escolhida usa pontos, linhas e arcos da quadra e errou em média 5 a 7
              cm em pontos de conferência. Tudo virou uma biblioteca aberta, independente do resto do projeto, que serve para qualquer
              esporte de quadra.
            </p>
            <Link href={`${REPO}/tree/main/libs/homography`} className="inline-block text-cyan underline">
              Ler a documentação da biblioteca court-homography
            </Link>
          </div>
        </div>
        <div className="mt-10">
          <MarkerTrail>
            <HomographyDemo />
          </MarkerTrail>
        </div>
      </section>

      <section aria-labelledby="decisoes" className="mt-24 sm:mt-32">
        <h2 id="decisoes" className="display text-5xl sm:text-7xl">
          Principais decisões
        </h2>
        <dl className="mt-10 grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
          {DECISIONS.map(([d, why]) => (
            <div key={d}>
              <dt className="text-xl font-semibold">{d}</dt>
              <dd className="mt-2 text-lg text-mute">{why}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
