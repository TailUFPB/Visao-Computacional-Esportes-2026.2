import Link from "next/link";

export default function NotFound() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
      <h1 className="display text-6xl sm:text-8xl">Fora da quadra</h1>
      <p className="mt-5 max-w-lg text-lg text-mute">
        Não encontramos esta página. O jogo ou jogador pode ter sido reprocessado com outro identificador.
      </p>
      <Link href="/jogos" className="btn btn-primary mt-8">
        Ver todos os jogos
      </Link>
    </section>
  );
}
