import Image from "next/image";
import Link from "next/link";
import { Suspense } from "react";

import { CurrentNav, SiteNav } from "./site-nav";

export function SiteHeader() {
  return (
    <header className="mx-auto flex w-full max-w-6xl items-center justify-between gap-3 px-4 py-4 sm:px-6 sm:py-5">
      <Link href="/" className="flex items-center gap-2.5 text-chalk">
        <Image src="/tail-logo.png" alt="" width={32} height={32} priority className="h-7 w-7 sm:h-8 sm:w-8" />
        <span className="display text-2xl tracking-normal">SpotAI</span>
        <span className="hidden text-sm text-mute sm:inline">da TAIL</span>
      </Link>
      <nav aria-label="Principal">
        <Suspense fallback={<SiteNav />}>
          <CurrentNav />
        </Suspense>
      </nav>
    </header>
  );
}
