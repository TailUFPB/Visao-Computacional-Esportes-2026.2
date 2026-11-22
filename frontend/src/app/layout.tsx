import type { Metadata } from "next";
import { Archivo } from "next/font/google";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

import "./globals.css";

// Uma família só: Archivo variável. Larga normal no texto, estreita (wdth) nos títulos.
const archivo = Archivo({ variable: "--font-archivo", subsets: ["latin"], axes: ["wdth"] });

export const metadata: Metadata = {
  title: { default: "SpotAI — scouting automático de basquete 3x3", template: "%s · SpotAI" },
  description:
    "Estatísticas de jogadores extraídas direto dos vídeos das partidas da Liga Paraibana de Basquete 3x3, com visão computacional. Projeto da TAIL.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="pt-BR" className={`${archivo.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <SiteHeader />
        <main className="flex-1">{children}</main>
        <SiteFooter />
      </body>
    </html>
  );
}
