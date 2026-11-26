import { usingDemoData } from "@/lib/api";

/** Selo honesto quando o site mostra os jogos sintéticos de demonstração (sem recado técnico para o visitante). */
export function DemoNotice({ className = "" }: { className?: string }) {
  if (!usingDemoData) return null;
  return <span className={`tag ${className}`}>Dados de demonstração</span>;
}
