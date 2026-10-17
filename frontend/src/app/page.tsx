import Link from "next/link";
import { Suspense } from "react";

import { DemoNotice } from "@/components/demo-notice";
import { GameCard } from "@/components/game-card";
import { HeroCourt } from "@/components/hero-court";
import { getGames } from "@/lib/api";

// As etapas do pipeline são uma sequência de verdade: a numeração do slide "Como funciona" fica.
const STEPS = [
  ["Vídeo", "Câmera fixa em diagonal, cobrindo a meia quadra."],
  ["Calibração", "Pontos, linhas e arcos da quadra FIBA 3x3 marcados uma vez por câmera."],
  ["Detecção e tracking", "RF-DETR encontra os jogadores; o rastreador mantém o mesmo ID entre quadros."],
  ["Homografia", "O ponto do pé de cada jogador vira coordenada real, em metros."],
  ["Filtro de quadra", "Só conta quem está na área de jogo: banco, torcida e aquecimento ficam de fora."],
  ["Times", "As cores dos uniformes de cada jogo separam claros e escuros, sem treinar modelo novo."],
  ["Arremessos", "Estimativa de pose (YOLO-pose) e classificador detectam cada tentativa."],
  ["Estatísticas", "Distância, velocidade, área, heatmaps e shotmap por jogador e por time."],
];

const METRICS = [
  ["Distância", "percorrida, em metros"],
  ["Velocidade", "média e máxima, em km/h"],
  ["Área", "de movimentação, em m²"],
  ["Tempo ativo", "em quadra, em segundos"],
];

export default function Home() {
  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-10 [&>*]:min-w-0 px-4 pt-8 pb-12 sm:px-6 sm:pt-10 sm:pb-20 lg:grid-cols-[1.05fr_1fr] lg:pt-16">
        <div>
          <p className="spaced text-xs text-mute sm:text-sm">VISÃO COMPUTACIONAL E ESPORTES</p>
          <h1 className="mt-5 font-display text-[clamp(4.5rem,22vw,11rem)] leading-[0.82] text-chalk [text-shadow:0_0_60px_rgba(30,200,255,0.35)]">
            SpotAI
          </h1>
          <p className="mt-6 max-w-xl text-base leading-relaxed text-chalk/90 sm:text-lg">
            Scouting automático para a Liga Paraibana de Basquete 3x3. A visão computacional assiste ao vídeo da
            partida e entrega as estatísticas de cada jogador, sem anotação manual jogo a jogo.
          </p>
          <div className="mt-8 grid gap-3 sm:flex sm:flex-wrap">
            <Link
              href="/jogos"
              className="rounded-lg bg-gradient-to-r from-court to-cyan px-5 py-3 text-center font-semibold text-abyss transition-opacity hover:opacity-90"
            >
              Ver jogos analisados
            </Link>
            <Link href="/tecnologia" className="rounded-lg border border-line px-5 py-3 text-center text-chalk hover:border-cyan/70">
              Entender a tecnologia
            </Link>
          </div>
        </div>
        <div className="mx-auto w-full max-w-sm lg:max-w-none">
          <HeroCourt />
        </div>
      </section>

      <section id="como-funciona" className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
        <h2 className="brush-title text-4xl sm:text-6xl">Como funciona</h2>
        {/* No celular vira lista compacta (número ao lado do texto); a partir de sm, os cards do slide. */}
        <ol className="mt-8 grid gap-5 sm:mt-10 sm:grid-cols-2 sm:gap-4 lg:grid-cols-4">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="flex gap-4 sm:block sm:rounded-[0.875rem] sm:border sm:border-line sm:bg-panel sm:p-5">
              <span className="w-10 shrink-0 font-display text-3xl leading-none text-cyan sm:w-auto sm:text-4xl">
                {String(i + 1).padStart(2, "0")}
              </span>
              <div>
                <h3 className="font-semibold sm:mt-1">{title}</h3>
                <p className="mt-1 text-sm leading-relaxed text-mute sm:mt-2">{text}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
        <h2 className="brush-title text-4xl sm:text-6xl">Métricas e saídas</h2>
        <p className="spaced mt-4 text-xs font-semibold text-cyan">POR JOGADOR E POR TIME</p>
        <dl className="mt-8 grid grid-cols-2 gap-3 sm:mt-10 sm:gap-4 lg:grid-cols-4">
          {METRICS.map(([name, unit]) => (
            <div key={name} className="panel p-4 sm:p-6">
              <dt className="font-display text-3xl leading-none sm:text-5xl">{name}</dt>
              <dd className="mt-2 text-sm text-mute sm:text-base">{unit}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-6 max-w-2xl text-mute">
          Cada jogo também ganha mapas de calor de posição e o shotmap com os arremessos marcados na meia quadra.
        </p>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 className="brush-title text-4xl sm:text-6xl">Últimos jogos</h2>
          <Link href="/jogos" className="text-cyan hover:underline">
            Todos os jogos
          </Link>
        </div>
        <div className="mt-8 space-y-6">
          <DemoNotice />
          <Suspense fallback={<p className="text-mute">Carregando jogos…</p>}>
            <LatestGames />
          </Suspense>
        </div>
      </section>
    </>
  );
}

async function LatestGames() {
  const games = (await getGames()).slice(0, 3);
  if (!games.length) {
    return <p className="text-mute">Nenhum jogo publicado ainda. Rode o pipeline e publique o primeiro.</p>;
  }
  return (
    <div className="grid gap-4 md:grid-cols-3">
      {games.map((g) => (
        <GameCard key={g.slug} game={g} />
      ))}
    </div>
  );
}
