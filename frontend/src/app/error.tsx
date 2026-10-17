"use client";

export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <section className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
      <h1 className="brush-title text-5xl">Falha ao carregar</h1>
      <p className="mt-4 max-w-lg text-mute">
        Os dados deste jogo não puderam ser carregados. Se o banco gratuito do Supabase ficou uma semana sem acesso, ele pausa: reative o
        projeto no painel do Supabase e tente de novo.
      </p>
      {error.digest ? <p className="mt-2 text-xs text-mute">Código do erro: {error.digest}</p> : null}
      <button type="button" onClick={reset} className="mt-8 rounded-lg border border-line px-5 py-3 hover:border-cyan/70">
        Tentar de novo
      </button>
    </section>
  );
}
