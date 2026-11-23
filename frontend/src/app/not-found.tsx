import Link from "next/link";

export default function NotFound() {
  return (
    <section className="mx-auto grid max-w-6xl items-center gap-10 px-4 py-16 sm:px-6 sm:py-24 lg:grid-cols-2">
      <div>
        <h1 className="display text-7xl sm:text-9xl">Bola fora</h1>
        <p className="mt-5 max-w-lg text-lg text-mute">
          Não encontramos esta página. O jogo ou jogador pode ter sido reprocessado com outro identificador.
        </p>
        <Link href="/jogos" className="btn btn-primary mt-8">
          Ver todos os jogos
        </Link>
      </div>
      {/* O canto da quadra, com a bola do lado de fora da linha. */}
      <svg viewBox="0 0 400 300" className="w-full max-w-md justify-self-center" fill="none" strokeLinecap="round" aria-hidden>
        <path d="M40 30 V230 H370" stroke="var(--chalk)" strokeOpacity="0.85" strokeWidth="5" />
        <path d="M300 60 C250 90 190 150 128 262" stroke="var(--cyan)" strokeWidth="5" strokeDasharray="14 14" />
        <circle cx="118" cy="272" r="20" stroke="#ff8a3d" strokeWidth="5" />
        <path d="M98 272 H138 M118 252 V292" stroke="#ff8a3d" strokeWidth="3" />
        <path d="M160 250 l22 22 M182 250 l-22 22" stroke="var(--red)" strokeWidth="5" />
      </svg>
    </section>
  );
}
