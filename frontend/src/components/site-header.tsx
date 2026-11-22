import Image from "next/image";
import Link from "next/link";

const NAV: { href: string; label: string; short?: string }[] = [
  { href: "/jogos", label: "Jogos" },
  { href: "/tecnologia", label: "Como funciona", short: "Método" },
  { href: "/equipe", label: "Equipe" },
];

export function SiteHeader() {
  return (
    <header className="mx-auto flex w-full max-w-6xl items-center justify-between gap-3 px-4 py-4 sm:px-6 sm:py-5">
      <Link href="/" className="flex items-center gap-2.5 text-chalk">
        <Image src="/tail-logo.png" alt="" width={32} height={32} priority className="h-7 w-7 sm:h-8 sm:w-8" />
        <span className="display text-2xl tracking-normal">SpotAI</span>
        <span className="hidden text-sm text-mute sm:inline">da TAIL</span>
      </Link>
      <nav aria-label="Principal">
        <ul className="flex items-center gap-1 text-[0.9375rem] sm:gap-2">
          {NAV.map((item) => (
            <li key={item.href}>
              <Link
                href={item.href}
                className="block rounded-full px-2.5 py-2 text-mute transition-colors hover:bg-board-3 hover:text-chalk sm:px-3.5"
              >
                {item.short ? (
                  <>
                    <span className="sm:hidden">{item.short}</span>
                    <span className="hidden sm:inline">{item.label}</span>
                  </>
                ) : (
                  item.label
                )}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </header>
  );
}
