# frontend — site do SpotAI

Site público do projeto: lista de jogos, estatísticas por jogador e por time, mapas de calor e shotmap.
Ele **só lê** dados da API (`backend/api`); nada de IA roda aqui.

Stack: Next.js 16 (App Router, Cache Components), React 19, TypeScript, Tailwind CSS v4. Hospedagem: Vercel (plano Hobby, grátis).

## Rodar localmente

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

Sem configuração nenhuma o site usa os **jogos de demonstração** de `src/data/demo/` (dados sintéticos,
com aviso na tela). Para ler da API:

```bash
cp .env.example .env.local     # SPOTAI_API_URL=http://localhost:8000
# em outro terminal: cd backend/api && uv run uvicorn main:app --reload
npm run dev
```

| Comando | O que faz |
|---|---|
| `npm run dev` | servidor de desenvolvimento |
| `npm run build` | build de produção (o mesmo que a Vercel roda) |
| `npm run start` | serve o build de produção |
| `npm run lint` | ESLint |
| `npx tsc --noEmit` | checagem de tipos (rode `npx next typegen` antes se os tipos de rota faltarem) |

## Variáveis de ambiente

| Variável | Onde | Para quê |
|---|---|---|
| `SPOTAI_API_URL` | `.env.local` / Vercel | URL da API. Vazia = dados de demonstração. Só é lida no servidor. |

O site não recebe nenhuma chave do Supabase: toda leitura passa pela API.

## Estrutura

```
src/
  app/                          rotas (App Router)
    page.tsx                    home: hero, "Como funciona", métricas, últimos jogos
    jogos/page.tsx              lista de jogos
    jogos/[slug]/page.tsx       jogo: distância por time, heatmap/shotmap, tabela de jogadores
    jogos/[slug]/jogadores/[trackId]/page.tsx   jogador: nota geral + radar de atributos, números, heatmap,
                                                arremessos, comparação com o jogo e zonas da quadra
    tecnologia/page.tsx         arquitetura em 4 camadas e explicação da homografia
    equipe/page.tsx             time da diretoria (como no slide do kickoff)
    error.tsx, not-found.tsx    estados de erro
    globals.css                 tokens de cor/fonte e estilos do tema
  components/
    court.tsx                   quadra 3x3 em SVG (metros → SVG) com camadas de heatmap e arremessos
    attribute-radar.tsx         radar (hexágono) dos atributos 0–99, com a média do jogo tracejada
    player-insights.tsx         página do jogador: comparação com o jogo, perfil de arremesso, onde joga
    game-explorer.tsx           parte interativa da página do jogo (client component)
    hero-court.tsx              quadra animada da home
    site-header.tsx, site-footer.tsx, game-card.tsx, demo-notice.tsx
  lib/
    api.ts                      busca dados (API ou demo), com cache de minutos ('use cache')
    types.ts                    tipos espelhados de backend/api/spotai_api/schemas.py
    attributes.ts               atributos 0–99 do jogador, estilo de jogo, percentis e zonas
    court.ts                    geometria da quadra FIBA 3x3 em metros e zonas (garrafão, meia, fora do arco)
    format.ts                   formatação pt-BR (m, km/h, m², duração, datas)
  data/demo/                    jogos sintéticos (gerados por backend/api/scripts/make_demo_data.py)
```

### Como os dados chegam

1. `lib/api.ts` chama `GET /v1/games`, `/v1/games/{slug}` e `/v1/games/{slug}/players/{trackId}`.
2. As funções usam `'use cache'` + `cacheLife('minutes')`: a página é servida do cache e revalidada
   em segundo plano, então a API (e o Supabase) recebem poucas requisições.
3. As páginas dinâmicas pré-geram os jogos conhecidos com `generateStaticParams`; jogos novos são
   renderizados na primeira visita.

### Atributos do jogador

O radar da página do jogador é calculado no site (`lib/attributes.ts`) a partir dos números que a API já entrega.
Cada atributo vai de 0 a 99 numa **faixa fixa**, para a nota ser comparável entre jogos:

| Sigla | Atributo | Fonte | 0 → 99 |
|---|---|---|---|
| VEL | Velocidade | velocidade máxima | 12 → 28 km/h |
| INT | Intensidade | velocidade média | 3 → 10 km/h |
| RES | Resistência | tempo em quadra ÷ duração do vídeo | 30% → 100% |
| COB | Cobertura | área de movimentação | 10 → 110 m² |
| ATQ | Ataque | arremessos por 10 min em quadra | 0 → 12 |
| PRE | Precisão | aproveitamento suavizado `(acertos+2)/(julgados+4)` | 20% → 70% |

A nota geral é a média dos atributos; o estilo de jogo vem do par de atributos mais altos. Sem arremesso com
resultado, PRE fica "—" e não entra na média.

### Coordenadas da quadra

A IA publica posições em **metros** na quadra FIBA 3x3 (origem no canto da linha de fundo).
`lib/court.ts` converte para o SVG invertendo o eixo y, para a cesta ficar embaixo. Heatmaps chegam como
grade de células de 0,5 m (`heatmap.grid`), não como imagem.

## Visual

Segue o slide de kickoff da Diretoria de Visão Computacional:

| Token | Cor | Uso |
|---|---|---|
| `night` | `#140306` | fundo (quase preto avermelhado) |
| `abyss` | `#060204` | fundo profundo, texto sobre botões |
| `court` | `#2563eb` | azul principal, bordas dos painéis |
| `cyan` | `#1ec8ff` | destaques, números, time escuro |
| `chalk` | `#eef3ff` | texto, linhas da quadra, time claro |
| `mute` | `#9aa6bd` | texto secundário |
| `miss` | `#ff5d73` | arremesso errado |

Fontes (Google Fonts via `next/font`): **Bebas Neue** para números e a marca, **Permanent Marker**
nos títulos em pincel (`.brush-title`), **Open Sans** no texto. A animação da home (a quadra "pousando"
da vista da câmera para a vista de cima) ilustra a homografia e é desligada com `prefers-reduced-motion`.

## Deploy na Vercel

Projeto separado com **Root Directory = `frontend`**; o framework é detectado sozinho.
Defina `SPOTAI_API_URL` em Settings → Environment Variables. Passo a passo completo em
[`docs/guias/deploy.md`](../docs/guias/deploy.md).

## Atualizar os dados de demonstração

```bash
cd backend/api
uv run python scripts/make_demo_data.py    # reescreve sample_data/ e frontend/src/data/demo/
```
