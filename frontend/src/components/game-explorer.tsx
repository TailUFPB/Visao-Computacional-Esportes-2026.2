"use client";

import Link from "next/link";
import { useMemo, useRef, useState } from "react";

import { fmt, playerName } from "@/lib/format";
import type { GameDetail, Heatmap, Player } from "@/lib/types";

import { Court } from "./court";

type Layer = "heatmap" | "shots";
type SortKey = "distance_m" | "max_speed_kmh" | "avg_speed_kmh" | "area_m2" | "active_time_s";

const COLUMNS: { key: SortKey; label: string; format: (v: number) => string }[] = [
  { key: "distance_m", label: "Distância", format: fmt.meters },
  { key: "avg_speed_kmh", label: "Vel. média", format: fmt.kmh },
  { key: "max_speed_kmh", label: "Vel. máxima", format: fmt.kmh },
  { key: "area_m2", label: "Área", format: fmt.area },
  { key: "active_time_s", label: "Em quadra", format: (v) => fmt.duration(v) },
];

// IDs com pouco tempo em quadra costumam ser fragmentos do rastreamento
const MIN_ACTIVE_S = 3;

export function GameExplorer({ game }: { game: GameDetail }) {
  const [layer, setLayer] = useState<Layer>("heatmap");
  const [focus, setFocus] = useState<string>("all"); // "all" | "team:<key>" | "player:<id>"
  const [sort, setSort] = useState<SortKey>("distance_m");
  const [showShort, setShowShort] = useState(false);
  const courtRef = useRef<HTMLDivElement>(null);

  const teamName = useMemo(() => new Map(game.teams.map((t) => [t.key, t])), [game.teams]);
  const players = useMemo(
    () =>
      game.players
        .filter((p) => showShort || p.active_time_s >= MIN_ACTIVE_S)
        .sort((a, b) => b[sort] - a[sort]),
    [game.players, showShort, sort],
  );
  const hidden = game.players.length - game.players.filter((p) => p.active_time_s >= MIN_ACTIVE_S).length;

  const { heatmap, shots, caption } = useMemo(() => {
    if (focus.startsWith("team:")) {
      const team = teamName.get(focus.slice(5));
      const keys = new Set(game.players.filter((p) => p.team_key === team?.key).map((p) => p.track_id));
      return { heatmap: team?.heatmap ?? null, shots: game.shots.filter((s) => s.track_id != null && keys.has(s.track_id)), caption: team?.name ?? "" };
    }
    if (focus.startsWith("player:")) {
      const id = Number(focus.slice(7));
      const player = game.players.find((p) => p.track_id === id);
      return { heatmap: player?.heatmap ?? null, shots: game.shots.filter((s) => s.track_id === id), caption: player ? playerName(player) : "" };
    }
    return { heatmap: game.heatmap, shots: game.shots, caption: "Todos os jogadores" };
  }, [focus, game, teamName]);

  // No celular a quadra fica acima da lista: rola até ela para mostrar o que mudou.
  const showOnCourt = (id: number) => {
    setFocus(`player:${id}`);
    const court = courtRef.current;
    if (!court || court.getBoundingClientRect().top >= 0) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    court.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  };

  const makes = shots.filter((s) => s.result === "make").length;
  const judged = shots.filter((s) => s.result != null).length;

  return (
    <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
      <div ref={courtRef} className="scroll-mt-4 lg:sticky lg:top-6 lg:self-start">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Camada da quadra">
          <Toggle active={layer === "heatmap"} onClick={() => setLayer("heatmap")}>
            Mapa de calor
          </Toggle>
          <Toggle active={layer === "shots"} onClick={() => setLayer("shots")}>
            Arremessos ({shots.length})
          </Toggle>
          <label className="w-full text-sm text-mute sm:ml-auto sm:w-auto">
            <span className="sr-only">Mostrar</span>
            <select
              value={focus}
              onChange={(e) => setFocus(e.target.value)}
              className="w-full rounded-md border border-line bg-abyss px-2 py-2 text-chalk sm:w-auto sm:py-1.5"
            >
              <option value="all">Todos</option>
              {game.teams.map((t) => (
                <option key={t.key} value={`team:${t.key}`}>
                  {t.name}
                </option>
              ))}
              {players.map((p) => (
                <option key={p.track_id} value={`player:${p.track_id}`}>
                  {playerName(p)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="panel mt-4 p-3">
          <Court
            template={game.court_template}
            width={game.court_width_m}
            length={game.court_length_m}
            heatmap={layer === "heatmap" ? heatmap : null}
            shots={layer === "shots" ? shots : undefined}
            title={`${layer === "heatmap" ? "Mapa de calor" : "Arremessos"}: ${caption}`}
            className="w-full"
          />
        </div>
        <p className="mt-3 text-sm text-mute">
          {caption}
          {layer === "shots" && judged ? ` · ${makes} de ${judged} convertidos` : ""}
          {layer === "heatmap" && !heatmap ? " · sem mapa de calor para esta seleção" : ""}
        </p>
        {layer === "shots" ? <ShotLegend /> : <HeatLegend heatmap={heatmap} />}
      </div>

      <div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-xl font-semibold">Jogadores</h2>
          <label className="flex items-center gap-2 text-sm text-mute md:hidden">
            Ordenar por
            <select
              value={sort}
              onChange={(e) => setSort(e.target.value as SortKey)}
              className="rounded-md border border-line bg-abyss px-2 py-2 text-chalk"
            >
              {COLUMNS.map((c) => (
                <option key={c.key} value={c.key}>
                  {c.label}
                </option>
              ))}
            </select>
          </label>
          {hidden > 0 ? (
            <label className="flex items-center gap-2 text-sm text-mute">
              <input type="checkbox" checked={showShort} onChange={(e) => setShowShort(e.target.checked)} className="accent-cyan" />
              Mostrar {hidden} IDs com menos de {MIN_ACTIVE_S} s em quadra
            </label>
          ) : null}
        </div>
        <ul className="mt-4 space-y-3 md:hidden">
          {players.map((p) => (
            <PlayerCard
              key={p.track_id}
              player={p}
              slug={game.slug}
              sort={sort}
              teamColor={p.team_key ? teamName.get(p.team_key)?.color ?? null : null}
              teamLabel={p.team_key ? teamName.get(p.team_key)?.name ?? "" : "Sem time"}
              selected={focus === `player:${p.track_id}`}
              onSelect={() => showOnCourt(p.track_id)}
            />
          ))}
        </ul>
        <div className="mt-4 hidden overflow-x-auto rounded-xl border border-line md:block">
          <table className="w-full text-sm whitespace-nowrap">
            <thead className="bg-court/10 text-left text-cyan">
              <tr>
                <th scope="col" className="px-2.5 py-3 font-semibold">Jogador</th>
                {COLUMNS.map((c) => (
                  <th key={c.key} scope="col" className="px-2.5 py-3 text-right font-semibold" aria-sort={sort === c.key ? "descending" : "none"}>
                    <button type="button" onClick={() => setSort(c.key)} className="hover:text-chalk">
                      {c.label}
                      {sort === c.key ? " ↓" : ""}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {players.map((p) => (
                <PlayerRow
                  key={p.track_id}
                  player={p}
                  slug={game.slug}
                  teamColor={p.team_key ? teamName.get(p.team_key)?.color ?? null : null}
                  teamLabel={p.team_key ? teamName.get(p.team_key)?.name ?? "" : "Sem time"}
                  selected={focus === `player:${p.track_id}`}
                  onSelect={() => setFocus(`player:${p.track_id}`)}
                />
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-mute">
          Um mesmo atleta pode aparecer com mais de um ID quando o rastreamento o perde (oclusão, saída de quadra). A
          re-identificação é um dos próximos passos do projeto.
        </p>
      </div>
    </div>
  );
}

type PlayerViewProps = {
  player: Player;
  slug: string;
  teamColor: string | null;
  teamLabel: string;
  selected: boolean;
  onSelect: () => void;
};

/** Versão em card da linha da tabela, para telas estreitas: as 5 métricas ficam visíveis sem rolar de lado. */
function PlayerCard(props: PlayerViewProps & { sort: SortKey }) {
  const { player: p } = props;
  return (
    <li className={`panel p-4 ${props.selected ? "border-cyan/70 bg-cyan/10" : ""}`}>
      <div className="flex items-center gap-2">
        <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: props.teamColor ?? "var(--mute)" }} title={props.teamLabel} />
        <Link href={`/jogos/${props.slug}/jogadores/${p.track_id}`} className="font-semibold text-chalk hover:text-cyan">
          {playerName(p)}
        </Link>
        <button
          type="button"
          onClick={props.onSelect}
          className="ml-auto rounded-md border border-line px-3 py-1.5 text-xs text-mute hover:text-cyan"
          aria-label={`Ver ${playerName(p)} na quadra`}
        >
          Ver na quadra
        </button>
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-x-3 gap-y-2">
        {COLUMNS.map((c) => (
          <div key={c.key}>
            <dt className={`text-xs ${props.sort === c.key ? "text-cyan" : "text-mute"}`}>{c.label}</dt>
            <dd className="font-display text-2xl leading-tight tabular-nums">{c.format(p[c.key])}</dd>
          </div>
        ))}
      </dl>
    </li>
  );
}

function PlayerRow(props: PlayerViewProps) {
  const { player: p } = props;
  return (
    <tr className={`border-t border-line/50 ${props.selected ? "bg-cyan/10" : "hover:bg-court/5"}`}>
      <th scope="row" className="px-2.5 py-2.5 text-left font-normal">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: props.teamColor ?? "var(--mute)" }} title={props.teamLabel} />
          <Link href={`/jogos/${props.slug}/jogadores/${p.track_id}`} className="text-chalk hover:text-cyan">
            {playerName(p)}
          </Link>
          <button type="button" onClick={props.onSelect} className="ml-1 text-xs text-mute hover:text-cyan" aria-label={`Ver ${playerName(p)} na quadra`}>
            na quadra
          </button>
        </div>
      </th>
      {COLUMNS.map((c) => (
        <td key={c.key} className="px-2.5 py-2.5 text-right tabular-nums">
          {c.format(p[c.key])}
        </td>
      ))}
    </tr>
  );
}

function Toggle({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={`flex-1 rounded-md px-3 py-2 text-sm transition-colors sm:flex-none sm:py-1.5 ${active ? "bg-court text-chalk" : "border border-line text-mute hover:text-chalk"}`}
    >
      {children}
    </button>
  );
}

function HeatLegend({ heatmap }: { heatmap: Heatmap | null }) {
  if (!heatmap) return null;
  return (
    <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-mute">
      <span>menos tempo</span>
      <span className="h-2 w-24 sm:w-32 rounded-full bg-gradient-to-r from-court/30 via-cyan to-white" />
      <span>mais tempo</span>
      <span className="ml-auto">células de {fmt.num(heatmap.cell_m, 1)} m</span>
    </div>
  );
}

function ShotLegend() {
  return (
    <div className="mt-3 flex flex-wrap gap-4 text-xs text-mute">
      <span className="flex items-center gap-1.5">
        <span className="h-3 w-3 rounded-full bg-make" /> convertido
      </span>
      <span className="flex items-center gap-1.5">
        <span className="font-bold text-miss">×</span> errado
      </span>
      <span className="flex items-center gap-1.5">
        <span className="h-3 w-3 rounded-full border border-make" /> sem resultado anotado
      </span>
    </div>
  );
}
