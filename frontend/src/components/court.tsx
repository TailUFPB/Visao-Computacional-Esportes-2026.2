import type { ReactNode } from "react";

import { courtPaths, courtSpec, rim, toSvg, type CourtSpec } from "@/lib/court";
import type { Heatmap, Shot } from "@/lib/types";

const MARGIN = 0.6;

type CourtProps = {
  template?: string;
  width?: number;
  length?: number;
  heatmap?: Heatmap | null;
  shots?: Shot[];
  title: string;
  className?: string;
  children?: (spec: CourtSpec) => ReactNode;
};

/** Meia quadra em metros, desenhada em SVG, com camadas opcionais de heatmap e arremessos. */
export function Court({ template = "fiba", width = 15, length = 11, heatmap, shots, title, className, children }: CourtProps) {
  const spec = courtSpec(template, width, length);
  const r = rim(spec);
  return (
    <svg
      viewBox={`${-MARGIN} ${-MARGIN} ${spec.width + 2 * MARGIN} ${spec.length + 2 * MARGIN}`}
      className={className}
      role="img"
      aria-label={title}
    >
      <defs>
        <linearGradient id="court-floor" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#0b1530" />
          <stop offset="1" stopColor="#0a0610" />
        </linearGradient>
        <filter id="heat-blur" x="-10%" y="-10%" width="120%" height="120%">
          <feGaussianBlur stdDeviation="0.35" />
        </filter>
      </defs>
      <rect x={0} y={0} width={spec.width} height={spec.length} fill="url(#court-floor)" />
      {heatmap ? <HeatmapLayer spec={spec} heatmap={heatmap} /> : null}
      <g fill="none" stroke="#eef3ff" strokeOpacity={0.85} strokeWidth={0.06} strokeLinecap="round">
        <rect x={0} y={0} width={spec.width} height={spec.length} />
        {courtPaths(spec).map((d) => (
          <path key={d} d={d} />
        ))}
      </g>
      <circle cx={r.x} cy={r.y} r={0.23} fill="none" stroke="#ff8a3d" strokeWidth={0.07} />
      {shots?.length ? <ShotsLayer spec={spec} shots={shots} /> : null}
      {children?.(spec)}
    </svg>
  );
}

function HeatmapLayer({ spec, heatmap }: { spec: CourtSpec; heatmap: Heatmap }) {
  const max = Math.max(1, ...heatmap.grid.flat());
  const c = heatmap.cell_m;
  return (
    <g filter="url(#heat-blur)">
      {heatmap.grid.flatMap((row, iy) =>
        row.map((value, ix) => {
          if (value <= 0) return null;
          const intensity = Math.sqrt(value / max);
          const p = toSvg(spec, ix * c, (iy + 1) * c);
          return (
            <rect
              key={`${ix}-${iy}`}
              x={p.x}
              y={p.y}
              width={c}
              height={c}
              fill={intensity > 0.7 ? "#e9fbff" : intensity > 0.4 ? "#1ec8ff" : "#2563eb"}
              fillOpacity={0.15 + 0.75 * intensity}
            />
          );
        }),
      )}
    </g>
  );
}

function ShotsLayer({ spec, shots }: { spec: CourtSpec; shots: Shot[] }) {
  return (
    <g>
      {shots.map((s, i) => {
        const p = toSvg(spec, s.x_m, s.y_m);
        if (s.result === "miss") {
          const d = 0.22;
          return (
            <g key={i} stroke="var(--miss)" strokeWidth={0.08} strokeLinecap="round">
              <line x1={p.x - d} y1={p.y - d} x2={p.x + d} y2={p.y + d} />
              <line x1={p.x - d} y1={p.y + d} x2={p.x + d} y2={p.y - d} />
            </g>
          );
        }
        return (
          <circle
            key={i}
            cx={p.x}
            cy={p.y}
            r={0.24}
            fill={s.result === "make" ? "var(--make)" : "none"}
            stroke="var(--make)"
            strokeWidth={0.07}
          />
        );
      })}
    </g>
  );
}
