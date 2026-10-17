import Link from "next/link";

import { TailMark } from "./tail-mark";

const NAV = [
  { href: "/jogos", label: "Jogos" },
  { href: "/tecnologia", label: "Como funciona" },
  { href: "/equipe", label: "Equipe" },
];

export function SiteHeader() {
  return (
    <header className="relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between gap-3 px-4 py-5 sm:px-6">
      <Link href="/" className="flex items-center gap-3 text-sm text-chalk/90 hover:text-chalk">
        <TailMark className="h-6 w-10 text-cyan" />
        <span className="hidden sm:inline">TAIL</span>
        <span className="font-display text-xl tracking-wide text-chalk">SpotAI</span>
      </Link>
      <nav aria-label="Principal">
        <ul className="flex items-center gap-1 text-sm sm:gap-2">
          {NAV.map((item) => (
            <li key={item.href}>
              <Link
                href={item.href}
                className="rounded-md px-2 py-1.5 text-mute transition-colors hover:bg-court/15 hover:text-chalk sm:px-3"
              >
                {item.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
      {/* triângulo ciano do canto dos slides */}
      <span aria-hidden className="absolute top-3 right-2 hidden h-0 w-0 border-t-[22px] border-l-[22px] border-t-cyan border-l-transparent lg:block" />
    </header>
  );
}
