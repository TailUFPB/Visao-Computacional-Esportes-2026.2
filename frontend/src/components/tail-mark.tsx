// Marca em rede (nós e arestas), inspirada no logo da TAIL do slide de abertura.
const NODES: [number, number][] = [
  [4, 4], [14, 9], [9, 16], [20, 14], [26, 20], [32, 14], [43, 16], [38, 9], [48, 4], [26, 28],
];
const EDGES: [number, number][] = [
  [0, 1], [1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 7], [5, 6], [6, 7], [7, 8], [4, 9], [2, 9], [6, 9],
];

export function TailMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 52 32" className={className} aria-hidden fill="none" stroke="currentColor">
      {EDGES.map(([a, b]) => (
        <line key={`${a}-${b}`} x1={NODES[a][0]} y1={NODES[a][1]} x2={NODES[b][0]} y2={NODES[b][1]} strokeWidth={1.2} opacity={0.7} />
      ))}
      {NODES.map(([x, y]) => (
        <rect key={`${x}-${y}`} x={x - 2} y={y - 2} width={4} height={4} rx={1} fill="currentColor" stroke="none" />
      ))}
    </svg>
  );
}
