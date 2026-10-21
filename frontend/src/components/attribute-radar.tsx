import { ATTRIBUTES, type Attributes } from "@/lib/attributes";

const RADIUS = 100;
const LABEL_RADIUS = RADIUS + 30;
const RINGS = [25, 50, 75, 99];
const MAX = 99;

type AttributeRadarProps = {
  attributes: Attributes;
  average?: Attributes;
  title: string;
  className?: string;
};

/** Ponto do eixo i (o primeiro aponta para cima) a uma distância proporcional ao valor 0–99. */
function point(i: number, value: number, radius = RADIUS) {
  const angle = -Math.PI / 2 + (i * 2 * Math.PI) / ATTRIBUTES.length;
  const r = (Math.max(0, value) / MAX) * radius;
  return { x: r * Math.cos(angle), y: r * Math.sin(angle) };
}

const polygon = (attrs: Attributes) =>
  ATTRIBUTES.map(({ key }, i) => {
    const p = point(i, attrs[key] ?? 0);
    return `${p.x.toFixed(2)},${p.y.toFixed(2)}`;
  }).join(" ");

/** Radar (hexágono) dos atributos 0–99, com a média do jogo tracejada por baixo. */
export function AttributeRadar({ attributes, average, title, className }: AttributeRadarProps) {
  const summary = ATTRIBUTES.map(({ key, label }) => `${label} ${attributes[key] ?? "sem dados"}`).join(", ");
  return (
    <figure className={className}>
      <svg viewBox="-165 -160 330 325" className="w-full" role="img" aria-label={`${title}: ${summary}`}>
        <defs>
          <radialGradient id="radar-fill" cx="0" cy="0" r={RADIUS} gradientUnits="userSpaceOnUse">
            <stop offset="0" stopColor="#1ec8ff" stopOpacity={0.15} />
            <stop offset="1" stopColor="#1ec8ff" stopOpacity={0.45} />
          </radialGradient>
        </defs>

        <g fill="none" stroke="var(--line)" strokeWidth={1}>
          {RINGS.map((ring) => (
            <polygon
              key={ring}
              points={ATTRIBUTES.map((_, i) => {
                const p = point(i, ring);
                return `${p.x.toFixed(2)},${p.y.toFixed(2)}`;
              }).join(" ")}
              strokeOpacity={ring === MAX ? 1 : 0.6}
            />
          ))}
          {ATTRIBUTES.map(({ key }, i) => {
            const p = point(i, MAX);
            return <line key={key} x1={0} y1={0} x2={p.x} y2={p.y} strokeOpacity={0.6} />;
          })}
        </g>

        {average ? (
          <polygon
            points={polygon(average)}
            fill="none"
            stroke="var(--chalk)"
            strokeOpacity={0.55}
            strokeWidth={1.5}
            strokeDasharray="5 4"
            strokeLinejoin="round"
          />
        ) : null}

        <g className="radar-grow">
          <polygon points={polygon(attributes)} fill="url(#radar-fill)" stroke="var(--cyan)" strokeWidth={2.5} strokeLinejoin="round" />
          {ATTRIBUTES.map(({ key }, i) => {
            const value = attributes[key];
            if (value == null) return null;
            const p = point(i, value);
            return <circle key={key} cx={p.x} cy={p.y} r={4} fill="var(--abyss)" stroke="var(--cyan)" strokeWidth={2} />;
          })}
        </g>

        {ATTRIBUTES.map(({ key, short }, i) => {
          const p = point(i, MAX, LABEL_RADIUS);
          const anchor = Math.abs(p.x) < 1 ? "middle" : p.x > 0 ? "start" : "end";
          const value = attributes[key];
          return (
            <text key={key} x={p.x} y={p.y} textAnchor={anchor} dominantBaseline="middle" className="font-display">
              <tspan x={p.x} dy="-0.45em" fontSize={15} fill="var(--mute)" letterSpacing="0.08em">
                {short}
              </tspan>
              <tspan x={p.x} dy="1.05em" fontSize={24} fill={value == null ? "var(--mute)" : "var(--chalk)"}>
                {value ?? "—"}
              </tspan>
            </text>
          );
        })}
      </svg>

      <figcaption className="mt-2 flex flex-wrap justify-center gap-x-5 gap-y-1 text-xs text-mute">
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-5 bg-cyan" /> jogador
        </span>
        {average ? (
          <span className="flex items-center gap-1.5">
            <span className="w-5 border-t border-dashed border-chalk/60" /> média do jogo
          </span>
        ) : null}
      </figcaption>

      <table className="sr-only">
        <caption>{title}</caption>
        <thead>
          <tr>
            <th scope="col">Atributo</th>
            <th scope="col">Jogador</th>
            {average ? <th scope="col">Média do jogo</th> : null}
          </tr>
        </thead>
        <tbody>
          {ATTRIBUTES.map(({ key, label }) => (
            <tr key={key}>
              <th scope="row">{label}</th>
              <td>{attributes[key] ?? "sem dados"}</td>
              {average ? <td>{average[key] ?? "sem dados"}</td> : null}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}
