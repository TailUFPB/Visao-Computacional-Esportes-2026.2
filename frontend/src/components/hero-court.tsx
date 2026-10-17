"use client";

import { useSyncExternalStore } from "react";

import { Court } from "./court";

// Trajetórias ilustrativas (metros) dos 6 jogadores do hero: 3 claros, 3 escuros.
const ROUTES: { team: 0 | 1; path: [number, number][] }[] = [
  { team: 0, path: [[3, 2.5], [4.5, 5], [6.5, 7.5], [4, 8.5], [2.5, 5.5], [3, 2.5]] },
  { team: 0, path: [[7.5, 9.5], [9.5, 8], [11, 9.5], [8.5, 10.2], [6, 9.3], [7.5, 9.5]] },
  { team: 0, path: [[12.5, 2], [13.6, 4.5], [11.5, 6.5], [10.5, 3.8], [12.5, 2]] },
  { team: 1, path: [[4, 3.5], [5.5, 6], [7, 6.8], [5, 9], [3.5, 6.2], [4, 3.5]] },
  { team: 1, path: [[8.2, 7.6], [10.2, 6.8], [11.8, 8.4], [9, 9.6], [7, 8.4], [8.2, 7.6]] },
  { team: 1, path: [[11.2, 2.6], [12.8, 5.2], [10.5, 5.6], [9.6, 2.2], [11.2, 2.6]] },
];
const DURATIONS = [11, 13, 9, 12, 14, 10];

function subscribe(callback: () => void) {
  const query = window.matchMedia("(prefers-reduced-motion: reduce)");
  query.addEventListener("change", callback);
  return () => query.removeEventListener("change", callback);
}
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export function HeroCourt() {
  const still = useSyncExternalStore(subscribe, prefersReducedMotion, () => true);
  return (
    <div className="court-land relative">
      <Court title="Meia quadra 3x3 vista de cima, com seis jogadores se movimentando" className="w-full drop-shadow-[0_0_40px_rgba(30,200,255,0.18)]">
        {(spec) =>
          ROUTES.map((route, i) => {
            const pts = route.path.map(([x, y]) => [x, spec.length - y]);
            const d = `M${pts.map((p) => p.join(",")).join(" L")}`;
            const fill = route.team === 0 ? "#eef3ff" : "#1ec8ff";
            return (
              <g key={i}>
                <path d={d} fill="none" stroke={fill} strokeOpacity={0.18} strokeWidth={0.05} strokeDasharray="0.15 0.2" />
                <circle r={0.32} fill={fill} cx={still ? pts[0][0] : 0} cy={still ? pts[0][1] : 0}>
                  {still ? null : (
                    <animateMotion dur={`${DURATIONS[i]}s`} repeatCount="indefinite" path={d} />
                  )}
                </circle>
              </g>
            );
          })
        }
      </Court>
    </div>
  );
}
