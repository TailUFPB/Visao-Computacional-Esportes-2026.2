import Image from "next/image";
import Link from "next/link";

const NAV: { href: string; label: string; short?: string }[] = [
  { href: "/jogos", label: "Jogos" },
  { href: "/tecnologia", label: "Como funciona", short: "Tecnologia" },
  { href: "/equipe", label: "Equipe" },
];

export function SiteHeader() {
  return (
    <header className="relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between gap-3 px-4 py-4 sm:px-6 sm:py-5">
      <Link href="/" className="flex items-center gap-3 text-sm text-chalk/90 hover:text-chalk">
        <Image src="/tail-logo.png" alt="" width={32} height={32} priority className="h-8 w-8" />
        <span className="hidden sm:inline">TAIL</span>
        <span className="font-display text-xl tracking-wide text-chalk">SpotAI</span>
      </Link>
      <nav aria-label="Principal">
        <ul className="flex items-center gap-0.5 text-sm sm:gap-2">
          {NAV.map((item) => (
            <li key={item.href}>
              <Link
                href={item.href}
                className="block rounded-md px-2 py-2 text-mute transition-colors hover:bg-court/15 hover:text-chalk sm:px-3"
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
      {/* triângulo ciano do canto dos slides */}
      <span aria-hidden className="absolute top-3 right-2 hidden h-0 w-0 border-t-[22px] border-l-[22px] border-t-cyan border-l-transparent lg:block" />
    </header>
  );
}
