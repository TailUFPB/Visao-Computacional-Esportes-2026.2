import Link from "next/link";

import { getGame, getGames } from "@/lib/api";
import { fmt, playerName } from "@/lib/format";
import type { Player, Team } from "@/lib/types";

import { CountUp } from "./count-up";
import { DemoNotice } from "./demo-notice";

const HEX = /^#?[0-9a-f]{6}$/i;

/** Resumo do último jogo analisado: quanto cada time correu e os destaques individuais. */
export async function LatestScoreboard() {
  const [latest] = await getGames();
  const game = latest ? await getGame(latest.slug) : null;
  if (!game) {
    return <p className="text-mute">Nenhum jogo publicado ainda.</p>;
  }
  const [home, away] = game.teams;
  const total = (home?.distance_m ?? 0) + (away?.distance_m ?? 0);
  const teamOf = (p: Player) => game.teams.find((t) => t.key === p.team_key) ?? null;

  const byDistance = [...game.players].sort((a, b) => b.distance_m - a.distance_m)[0];
  const bySpeed = [...game.players].sort((a, b) => b.max_speed_kmh - a.max_speed_kmh)[0];
  const shotsBy = new Map<number, number>();
  for (const s of game.shots) if (s.track_id != null) shotsBy.set(s.track_id, (shotsBy.get(s.track_id) ?? 0) + 1);
  const [shooterId, shooterCount] = [...shotsBy].sort((a, b) => b[1] - a[1])[0] ?? [null, 0];
  const shooter = game.players.find((p) => p.track_id === shooterId);
  const minutes = game.duration_s != null ? Math.round(game.duration_s / 60) : null;

  return (
    <div className="overflow-hidden rounded-2xl bg-board-2">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 bg-board-3 px-5 py-3 sm:px-10">
        <span className="display text-2xl">{game.title}</span>
        <span className="text-mute">
          {fmt.date(game.played_at)}
          {minutes != null ? ` · ${minutes} min de vídeo` : ""}
        </span>
        <DemoNotice className="sm:ml-auto" />
      </div>

      <div className="px-5 py-7 sm:px-10 sm:py-10">
        <h3 className="text-lg font-semibold">Quanto cada time correu</h3>
        <div className="mt-4 grid grid-cols-2 items-end gap-6">
          {home ? <TeamDistance team={home} /> : null}
          {away ? <TeamDistance team={away} alignEnd /> : null}
        </div>
        {home && away && total > 0 ? (
          <div
            className="mt-5 flex h-4 gap-1"
            role="img"
            aria-label={`${home.name} correu ${Math.round((home.distance_m / total) * 100)}% do total`}
          >
            <span className="rounded-full" style={{ width: `${(home.distance_m / total) * 100}%`, background: barColor(home) }} />
            <span className="flex-1 rounded-full" style={{ background: barColor(away) }} />
          </div>
        ) : null}
        <p className="mt-4 max-w-2xl text-mute">
          A soma do caminho de todos os jogadores do time. A IA acompanhou {game.players_count} jogadores e encontrou {game.shots_count}{" "}
          arremessos neste vídeo.
        </p>

        <h3 className="mt-10 text-lg font-semibold">Destaques do jogo</h3>
        <ul className="mt-4 grid gap-3 md:grid-cols-3">
          {byDistance ? (
            <Highlight slug={game.slug} title="Quem mais correu" player={byDistance} team={teamOf(byDistance)}>
              <CountUp value={byDistance.distance_m} /> m
            </Highlight>
          ) : null}
          {bySpeed ? (
            <Highlight slug={game.slug} title="Pique mais rápido" player={bySpeed} team={teamOf(bySpeed)}>
              <CountUp value={bySpeed.max_speed_kmh} digits={1} /> km/h
            </Highlight>
          ) : null}
          {shooter ? (
            <Highlight slug={game.slug} title="Quem mais arremessou" player={shooter} team={teamOf(shooter)}>
              <CountUp value={shooterCount} /> arremessos
            </Highlight>
          ) : null}
        </ul>

        <Link href={`/jogos/${game.slug}`} className="btn btn-primary mt-8">
          Abrir o jogo completo
        </Link>
      </div>
    </div>
  );
}

/** Texto escuro ou claro, o que ler melhor sobre a cor do time. */
function inkOn(hex: string) {
  const n = parseInt(hex.replace("#", ""), 16);
  const lum = (0.2126 * (n >> 16) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255;
  return lum > 0.45 ? "#100c0e" : "#eef3ff";
}

const barColor = (team: Team) => (team.color && HEX.test(team.color) ? team.color : "var(--mute)");

function TeamDistance({ team, alignEnd }: { team: Team; alignEnd?: boolean }) {
  const valid = team.color && HEX.test(team.color);
  return (
    <div className={alignEnd ? "text-right" : ""}>
      <p
        className="display inline-block rounded-md px-3 py-1.5 text-xl sm:text-2xl"
        style={valid ? { background: team.color!, color: inkOn(team.color!) } : { background: "var(--board-3)" }}
      >
        {team.name}
      </p>
      <p className="display mt-3 text-[clamp(3rem,9vw,7rem)] leading-[0.85] whitespace-nowrap">
        <CountUp value={team.distance_m} />
        <span className="text-[0.45em] text-mute"> m</span>
      </p>
    </div>
  );
}

function Highlight({
  slug,
  title,
  player,
  team,
  children,
}: {
  slug: string;
  title: string;
  player: Player;
  team: Team | null;
  children: React.ReactNode;
}) {
  return (
    <li>
      <Link
        href={`/jogos/${slug}/jogadores/${player.track_id}`}
        className="block h-full rounded-xl bg-board-3 p-5 transition-colors hover:bg-[#2f282d]"
      >
        <p className="text-mute">{title}</p>
        <p className="display mt-2 text-4xl text-cyan">{children}</p>
        <p className="mt-3 flex items-center gap-2 font-semibold">
          <span className="h-3 w-3 rounded-full" style={{ background: team ? barColor(team) : "var(--mute)" }} aria-hidden />
          {playerName(player)}
          {team ? <span className="font-normal text-mute">· {team.name}</span> : null}
        </p>
      </Link>
    </li>
  );
}
