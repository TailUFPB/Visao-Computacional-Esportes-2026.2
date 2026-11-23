// Marcas de prancheta: X, O e setas riscados à mão. São enfeite, então ficam fora da leitura de tela.
const STROKE = {
  fill: "none",
  strokeWidth: 5,
  strokeLinecap: "round",
  strokeLinejoin: "round",
} as const;

/** "X O →" ao lado de um título: ataque, defesa e o corte. */
export function PlayMarks({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 150 44" className={`hidden h-[0.5em] w-auto sm:inline-block ${className}`} aria-hidden>
      <path d="M5 6 Q15 17 30 37 M30 5 Q19 18 6 38" stroke="var(--red)" {...STROKE} />
      <path d="M66 5 C77 4 84 12 83 22 C82 32 73 39 63 37 C54 35 49 27 51 17 C53 9 59 5 69 6" stroke="var(--chalk)" {...STROKE} />
      <path d="M100 30 C112 14 126 12 142 20 M142 20 l-13 1 M142 20 l-5 -12" stroke="var(--cyan)" {...STROKE} />
    </svg>
  );
}

/** Seta comprida de marcador, para apontar o que mexer. */
export function HandArrow({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 120 90" className={className} aria-hidden>
      <path d="M8 10 C52 6 92 26 100 76 M100 76 l-17 -12 M100 76 l11 -18" stroke="var(--red)" {...STROKE} />
    </svg>
  );
}

/** Divisor de seção: a linha do meio da quadra com o círculo central. */
export function CourtDivider() {
  return (
    <div className="mx-auto flex max-w-6xl items-center px-4 sm:px-6" aria-hidden>
      <span className="h-0.5 flex-1 bg-chalk/20" />
      <svg viewBox="0 0 76 76" className="h-16 w-16 shrink-0 sm:h-19 sm:w-19">
        <circle cx="38" cy="38" r="36" fill="none" stroke="var(--chalk)" strokeOpacity="0.2" strokeWidth="2" />
        <path d="M0 38 H76" stroke="var(--chalk)" strokeOpacity="0.2" strokeWidth="2" />
        <circle cx="38" cy="38" r="3.5" fill="var(--red)" />
      </svg>
      <span className="h-0.5 flex-1 bg-chalk/20" />
    </div>
  );
}

/** Jogada antiga mal apagada no fundo da prancheta. */
export function ErasedPlay({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 520 300" className={className} fill="none" stroke="var(--chalk)" strokeWidth={5} strokeLinecap="round" aria-hidden>
      <path d="M40 250 C120 150 210 120 300 150" strokeDasharray="14 12" />
      <path d="M300 150 C360 170 420 120 470 50 M470 50 l-22 8 M470 50 l2 24" />
      <path d="M20 232 l28 34 M48 232 l-28 34" />
      <path d="M200 60 l28 34 M228 60 l-28 34" />
      <circle cx="300" cy="150" r="19" />
      <circle cx="395" cy="230" r="19" />
      <path d="M395 211 C380 170 350 160 318 156" strokeDasharray="14 12" />
    </svg>
  );
}

/** Risco de marcador vermelho embaixo de uma palavra. */
export function MarkerUnderline({ children }: { children: React.ReactNode }) {
  return (
    <span className="relative inline-block">
      {children}
      <svg viewBox="0 0 260 14" preserveAspectRatio="none" className="absolute -bottom-[0.1em] left-0 h-[0.13em] w-full" aria-hidden>
        <path
          className="marker-draw"
          d="M3 9 C48 3 96 4 140 7 S226 4 257 8"
          pathLength={1}
          fill="none"
          stroke="var(--red)"
          strokeWidth={7}
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </span>
  );
}
