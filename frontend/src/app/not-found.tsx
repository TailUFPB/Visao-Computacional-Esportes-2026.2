import Link from "next/link";

export default function NotFound() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
      <h1 className="brush-title text-5xl">Fora da quadra</h1>
      <p className="mt-4 max-w-lg text-mute">
        Não encontramos esta página. O jogo ou jogador pode ter sido reprocessado com outro identificador.
      </p>
      <Link href="/jogos" className="mt-8 inline-block text-cyan hover:underline">
        Ver todos os jogos
      </Link>
    </section>
  );
}
