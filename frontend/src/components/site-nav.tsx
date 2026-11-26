"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV: { href: string; label: string; short?: string }[] = [
  { href: "/jogos", label: "Jogos" },
  { href: "/tecnologia", label: "Como funciona", short: "Método" },
  { href: "/equipe", label: "Equipe" },
];

/** Menu principal. A página em que você está fica riscada de marcador vermelho. */
export function SiteNav({ pathname }: { pathname?: string }) {
  return (
    <ul className="flex items-center gap-1 text-[0.9375rem] sm:gap-2">
      {NAV.map((item) => {
        const current = pathname === item.href || pathname?.startsWith(`${item.href}/`);
        return (
          <li key={item.href}>
            <Link
              href={item.href}
              aria-current={current ? "page" : undefined}
              className={`relative block rounded-full px-2.5 py-2 transition-colors hover:bg-board-3 hover:text-chalk sm:px-3.5 ${
                current ? "text-chalk" : "text-mute"
              }`}
            >
              {item.short ? (
                <>
                  <span className="sm:hidden">{item.short}</span>
                  <span className="hidden sm:inline">{item.label}</span>
                </>
              ) : (
                item.label
              )}
              {current ? (
                <svg
                  viewBox="0 0 100 8"
                  preserveAspectRatio="none"
                  className="absolute right-2.5 bottom-0.5 left-2.5 h-1.5 w-[calc(100%-1.25rem)] sm:right-3.5 sm:left-3.5 sm:w-[calc(100%-1.75rem)]"
                  aria-hidden
                >
                  <path
                    d="M2 5 C22 2 44 3 60 4 S88 3 98 5"
                    fill="none"
                    stroke="var(--red)"
                    strokeWidth={3}
                    strokeLinecap="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              ) : null}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

/** Lê a rota atual; fica separado para poder entrar num Suspense. */
export function CurrentNav() {
  return <SiteNav pathname={usePathname()} />;
}
