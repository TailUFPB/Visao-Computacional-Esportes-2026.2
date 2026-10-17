import { usingDemoData } from "@/lib/api";

/** Aviso honesto quando o site está mostrando os jogos sintéticos de demonstração. */
export function DemoNotice() {
  if (!usingDemoData) return null;
  return (
    <p className="rounded-lg border border-cyan/30 bg-cyan/5 px-4 py-3 text-sm text-mute">
      Você está vendo <strong className="text-chalk">dados sintéticos de demonstração</strong>. Para mostrar jogos
      reais, configure <code className="text-cyan">SPOTAI_API_URL</code> apontando para a API do projeto.
    </p>
  );
}
