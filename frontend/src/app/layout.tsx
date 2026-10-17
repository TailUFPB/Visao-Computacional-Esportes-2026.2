import type { Metadata } from "next";
import { Bebas_Neue, Open_Sans, Permanent_Marker } from "next/font/google";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

import "./globals.css";

const display = Bebas_Neue({ variable: "--font-display", weight: "400", subsets: ["latin"] });
const brush = Permanent_Marker({ variable: "--font-brush", weight: "400", subsets: ["latin"] });
const body = Open_Sans({ variable: "--font-body", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "SpotAI — scouting automático de basquete 3x3", template: "%s · SpotAI" },
  description:
    "Estatísticas de jogadores extraídas direto dos vídeos das partidas da Liga Paraibana de Basquete 3x3, com visão computacional. Projeto da TAIL.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="pt-BR" className={`${display.variable} ${brush.variable} ${body.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <SiteHeader />
        <main className="flex-1">{children}</main>
        <SiteFooter />
      </body>
    </html>
  );
}
