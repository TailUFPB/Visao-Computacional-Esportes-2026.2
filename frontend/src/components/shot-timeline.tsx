import type { GameDetail } from "@/lib/types";

/** Linha do tempo: cada arremesso no minuto em que aconteceu, uma faixa por time. */
export function ShotTimeline({ game }: { game: GameDetail }) {
  if (!game.shots.length) return null;
  const fps = game.fps ?? 30;
  const lastShot = Math.max(...game.shots.map((s) => s.frame)) / fps;
  const duration = Math.max(game.duration_s ?? 0, lastShot, 1);
  const teamOf = new Map(game.players.map((p) => [p.track_id, p.team_key]));
  const lanes = game.teams.map((t) => ({
    team: t,
    shots: game.shots.filter((s) => s.track_id != null && teamOf.get(s.track_id) === t.key),
  }));
  const minutes = Math.floor(duration / 60);
  const step = minutes > 12 ? 5 : minutes > 5 ? 2 : 1;
  const ticks = Array.from({ length: Math.floor(minutes / step) + 1 }, (_, i) => i * step).filter((m) => (m * 60) / duration < 0.97);

  return (
    <section aria-labelledby="linha-do-tempo" className="mt-10 rounded-2xl bg-board-2 px-5 py-7 sm:px-10 sm:py-9">
      <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3">
        <h2 id="linha-do-tempo" className="display text-4xl sm:text-5xl">
          Arremessos no tempo
        </h2>
        <ul className="flex gap-5 text-[0.9375rem] text-mute">
          <li className="flex items-center gap-2">
            <span className="h-3.5 w-3.5 rounded-full bg-make" aria-hidden /> cesta
          </li>
          <li className="flex items-center gap-2">
            <span className="h-3.5 w-1 rounded-full bg-miss" aria-hidden /> erro
          </li>
        </ul>
      </div>
      <div className="mt-7 space-y-3">
        {lanes.map(({ team, shots }) => {
          const makes = shots.filter((s) => s.result === "make").length;
          return (
            <div key={team.key} className="grid items-center gap-x-4 gap-y-1 sm:grid-cols-[9rem_1fr]">
              <p className="font-semibold">
                {team.name}
                <span className="ml-2 font-normal text-mute">
                  {makes} de {shots.length}
                </span>
              </p>
              <div
                className="relative h-11 rounded-lg bg-board-3"
                role="img"
                aria-label={`${team.name}: ${shots.length} arremessos, ${makes} cestas`}
              >
                {shots.map((s, i) => {
                  const t = s.frame / fps;
                  const label = `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")} · ${s.result === "make" ? "cesta" : "erro"}`;
                  return (
                    <span
                      key={i}
                      title={label}
                      className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full ${
                        s.result === "make" ? "h-3.5 w-3.5 bg-make" : "h-5 w-1 bg-miss"
                      }`}
                      style={{ left: `${2 + (t / duration) * 96}%` }}
                    />
                  );
                })}
              </div>
            </div>
          );
        })}
        <div className="grid gap-x-4 sm:grid-cols-[9rem_1fr]">
          <span className="hidden sm:block" />
          <div className="relative h-6 text-[0.9375rem] text-mute" aria-hidden>
            {ticks.map((m) => (
              <span key={m} className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${2 + ((m * 60) / duration) * 96}%` }}>
                {m} min
              </span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
