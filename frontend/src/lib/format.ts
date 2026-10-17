const number = (digits: number) =>
  new Intl.NumberFormat("pt-BR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const fmt = {
  meters: (v: number) => `${number(0).format(v)} m`,
  kmh: (v: number) => `${number(1).format(v)} km/h`,
  area: (v: number) => `${number(0).format(v)} m²`,
  num: (v: number, digits = 1) => number(digits).format(v),
  duration: (seconds: number | null) => {
    if (seconds == null) return "—";
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    return `${m}min ${String(s).padStart(2, "0")}s`;
  },
  date: (iso: string | null) =>
    iso
      ? new Intl.DateTimeFormat("pt-BR", { day: "2-digit", month: "short", year: "numeric", timeZone: "UTC" }).format(
          new Date(`${iso}T00:00:00Z`),
        )
      : "Sem data",
};

export function playerName(p: { label: string | null; track_id: number }) {
  return p.label ?? `Jogador #${p.track_id}`;
}
