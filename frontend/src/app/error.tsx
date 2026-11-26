"use client";

export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <section className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
      <h1 className="display text-6xl sm:text-8xl">Falha ao carregar</h1>
      <p className="mt-5 max-w-lg text-lg text-mute">
        Os dados deste jogo não puderam ser carregados. Se o banco gratuito do Supabase ficou uma semana sem acesso, ele pausa: reative o
        projeto no painel do Supabase e tente de novo.
      </p>
      {error.digest ? <p className="mt-2 text-[0.9375rem] text-mute">Código do erro: {error.digest}</p> : null}
      <button type="button" onClick={reset} className="btn btn-primary mt-8">
        Tentar de novo
      </button>
    </section>
  );
}
