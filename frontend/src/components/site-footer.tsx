import Link from "next/link";

const REPO = "https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2";

export function SiteFooter() {
  return (
    <footer className="mt-16 border-t sm:mt-24 border-line/60">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-8 text-sm text-mute sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>
          SpotAI é um projeto da Diretoria de Visão Computacional da TAIL (UFPB), feito para a Liga Paraibana de
          Basquete 3x3.
        </p>
        <div className="flex flex-wrap gap-x-5 gap-y-2">
          <Link href={REPO} className="hover:text-chalk">
            Código no GitHub
          </Link>
          <Link href={`${REPO}/tree/main/libs/homography`} className="hover:text-chalk">
            Biblioteca de homografia
          </Link>
        </div>
      </div>
    </footer>
  );
}
