import { heatmapByZone, percentile, regularPlayers, shotsByZone } from "@/lib/attributes";
import { ZONE_LABELS, type CourtZone } from "@/lib/court";
import { fmt } from "@/lib/format";
import type { GameDetail, Player, PlayerDetail } from "@/lib/types";

const ZONES: CourtZone[] = ["garrafao", "media", "fora"];
const ZONE_COLORS: Record<CourtZone, string> = { garrafao: "bg-cyan", media: "bg-court", fora: "bg-red" };

type Metric = { label: string; value: (p: Player) => number; format: (v: number) => string };

/** Detalhes da página do jogador: comparação com o jogo, zonas de arremesso e onde ele joga. */
export function PlayerInsights({ player, game }: { player: PlayerDetail; game: GameDetail }) {
  const shotCount = (p: Player) => game.shots.filter((s) => s.track_id === p.track_id).length;
  const metrics: Metric[] = [
    { label: "Distância", value: (p) => p.distance_m, format: fmt.meters },
    { label: "Velocidade máxima", value: (p) => p.max_speed_kmh, format: fmt.kmh },
    { label: "Velocidade média", value: (p) => p.avg_speed_kmh, format: fmt.kmh },
    { label: "Área de movimentação", value: (p) => p.area_m2, format: fmt.area },
    { label: "Tempo em quadra", value: (p) => p.active_time_s, format: (v) => fmt.duration(v) },
    { label: "Arremessos", value: shotCount, format: (v) => fmt.num(v, 0) },
  ];

  return (
    <div className="mt-12 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
      <section className="rounded-2xl bg-board-2 p-5 sm:p-8" aria-labelledby="comparacao">
        <h2 id="comparacao" className="display text-4xl">
          Comparado ao jogo
        </h2>
        <p className="mt-2 text-mute">Barra: o jogador. Traço: média dos jogadores da partida.</p>
        <ul className="mt-5 space-y-5">
          {metrics.map((m) => (
            <MetricBar key={m.label} metric={m} player={player} game={game} />
          ))}
        </ul>
      </section>

      <div className="space-y-8">
        <ShotZones player={player} />
        <PresenceZones player={player} />
      </div>
    </div>
  );
}

function MetricBar({ metric, player, game }: { metric: Metric; player: Player; game: GameDetail }) {
  const values = regularPlayers(game).map(metric.value);
  const own = metric.value(player);
  const max = Math.max(own, ...values) || 1;
  const avg = values.length ? values.reduce((s, v) => s + v, 0) / values.length : own;
  const rank = percentile(player, game, metric.value);
  return (
    <li>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-mute">{metric.label}</span>
        <span className="display text-3xl text-chalk">{metric.format(own)}</span>
      </div>
      <div className="relative mt-2 h-2.5 rounded-full bg-board-3">
        <div className="h-full rounded-full bg-cyan" style={{ width: `${(own / max) * 100}%` }} />
        <div
          className="absolute -top-1 h-4.5 w-0.5 rounded bg-chalk/80"
          style={{ left: `calc(${(avg / max) * 100}% - 1px)` }}
          title={`Média do jogo: ${metric.format(avg)}`}
        />
      </div>
      <p className="mt-1.5 flex justify-between gap-3 text-[0.9375rem] text-mute">
        <span>média {metric.format(avg)}</span>
        {rank != null ? <span className={rank >= 50 ? "text-cyan" : ""}>acima de {rank}% dos jogadores</span> : null}
      </p>
    </li>
  );
}

function ShotZones({ player }: { player: PlayerDetail }) {
  const split = shotsByZone(player.shots);
  const total = player.shots.length;
  return (
    <section className="rounded-2xl bg-board-2 p-5 sm:p-8" aria-labelledby="zonas-arremesso">
      <h2 id="zonas-arremesso" className="display text-4xl">
        Perfil de arremesso
      </h2>
      {total === 0 ? (
        <p className="mt-3 text-mute">Nenhum arremesso detectado para este jogador.</p>
      ) : (
        <ul className="mt-5 space-y-4">
          {ZONES.map((zone) => {
            const z = split[zone];
            return (
              <li key={zone}>
                <div className="flex items-baseline justify-between gap-3">
                  <span className="text-mute">{ZONE_LABELS[zone]}</span>
                  <span>
                    <span className="display text-3xl">{z.attempts}</span>
                    <span className="ml-2 text-[0.9375rem] text-mute">
                      {z.judged ? `${z.makes}/${z.judged} · ${fmt.num((z.makes / z.judged) * 100, 0)}%` : "sem resultado"}
                    </span>
                  </span>
                </div>
                <div className="mt-2 h-2 rounded-full bg-board-3">
                  <div className="h-full rounded-full bg-cyan" style={{ width: `${(z.attempts / total) * 100}%` }} />
                </div>
              </li>
            );
          })}
        </ul>
      )}
      <p className="mt-4 text-[0.9375rem] text-mute">No 3x3, arremessos de fora do arco valem 2 pontos.</p>
    </section>
  );
}

function PresenceZones({ player }: { player: PlayerDetail }) {
  if (!player.heatmap) return null;
  const share = heatmapByZone(player.heatmap);
  return (
    <section className="rounded-2xl bg-board-2 p-5 sm:p-8" aria-labelledby="zonas-presenca">
      <h2 id="zonas-presenca" className="display text-4xl">
        Onde joga
      </h2>
      <div className="mt-5 flex h-3 overflow-hidden rounded-full" aria-hidden>
        {ZONES.map((zone) => (
          <div key={zone} className={ZONE_COLORS[zone]} style={{ width: `${share[zone] * 100}%` }} />
        ))}
      </div>
      <dl className="mt-4 grid grid-cols-3 gap-3">
        {ZONES.map((zone) => (
          <div key={zone}>
            <dt className="flex items-center gap-1.5 text-[0.9375rem] text-mute">
              <span className={`h-2.5 w-2.5 rounded-full ${ZONE_COLORS[zone]}`} />
              {ZONE_LABELS[zone]}
            </dt>
            <dd className="display text-4xl">{fmt.num(share[zone] * 100, 0)}%</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-[0.9375rem] text-mute">Fração do tempo em quadra, a partir do mapa de calor.</p>
    </section>
  );
}
