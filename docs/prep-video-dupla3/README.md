# Preparação de vídeo — Dupla 3 (issue #4)

> **Por que isto está aqui e não no repositório antigo.**
> A issue #4 pede para commitar os CSVs de corte em
> [carlimmsantos/visao-computacional-3x3](https://github.com/carlimmsantos/visao-computacional-3x3)
> e abrir PR de lá. O push foi recusado: a conta `jvchaaves` tem apenas
> permissão de leitura naquele repositório, enquanto as outras duplas têm
> escrita e já subiram seus branches.
>
> ```
> remote: Permission to carlimmsantos/visao-computacional-3x3.git denied to jvchaaves.
> fatal: unable to access '...': The requested URL returned error: 403
> ```
>
> Os commits existem localmente no branch `feature/prep-video/joao-sarah`
> do repositório antigo (`4cece78` e `ad69687`) e serão publicados lá assim
> que a permissão sair. Enquanto isso, os artefatos ficam aqui para o grupo
> não ficar sem acesso ao trabalho.

## O que foi feito

Seis partidas do `Torneio 3X3 - LPB - 3` foram assistidas e limpas: os jogos
1 a 6, que é a metade da issue #4 referente ao vídeo 3.

| Jogo | Original | Limpo | Bola em jogo |
|---|---|---|---|
| 1 GUARANI vs MANIACAS | 14,3 min | 8,0 min | 56% |
| 2 GBA KINGS vs GUARANI | 14,8 min | 10,6 min | 71% |
| 3 BOTAFOGO vs BOTAFOGO B | 15,4 min | 8,0 min | 52% |
| 4 DYNAMITE vs GUARANI | 15,0 min | 11,0 min | 73% |
| 5 GUARANI vs BOTAFOGO | 14,0 min | 9,6 min | 68% |
| 6 GUARANI vs BOTAFOGO | 15,6 min | 10,3 min | 66% |
| **Total** | **89,0 min** | **57,3 min** | **64%** |

O CSV com os 126 cortes está em `cortes_internos_bola_em_jogo.csv`, no
formato que o `remover_trechos.py` do repositório antigo consome:
`video,inicio,fim,motivo`.

## Onde estão os vídeos

Pasta do Drive da dupla, dentro da pasta oficial que o README deste
repositório aponta:

**Limpos - Dupla 3 (bola em jogo)**
<https://drive.google.com/drive/folders/10sN4G54khnZ_CbYy5nEKczX3yZH9yPdL>

Criamos uma subpasta em vez de jogar na raiz porque **a pasta oficial já tem
arquivos com estes mesmos nomes**, da rodada anterior e com o critério
conservador. O Drive aceita nomes repetidos sem avisar, e aí ninguém
distingue as duas versões. Sugerimos que as outras duplas façam o mesmo.

Dentro da subpasta há um `LEIA-ME` com as durações por jogo e o critério.

Os vídeos limpos **não** estão versionados. Vão para a pasta do Drive
linkada no README deste repositório, conforme o passo 4 da issue. Três dos
seis arquivos passam do limite de 100 MiB do GitHub, então commitá-los não
seria possível nem se quiséssemos.

## Critério usado, e onde ele diverge da issue

Cortamos **toda lacuna sem bola em jogo**, inclusive reposições curtas de 9
a 19 segundos. É o critério do README da pasta `Corte_videos` do repositório
antigo, que manda remover qualquer trecho sem bola em jogo.

A issue #4 descreve um critério mais conservador: "jogo parado, não bola
parada", listando apenas timeout, intervalo, jogador caído e discussão com
árbitro. Por esse critério o material retido subiria de 64% para perto de
88%.

A dupla optou conscientemente pelo corte mais agressivo, por gerar dado de
treino mais limpo. **Vale a decisão do grupo antes de valer como padrão**,
já que as outras duplas seguiram o texto da issue. Refazer é barato: as
marcações estão salvas e basta rodar `marcar_jogadas.py --min-corte 30`,
sem reassistir nada. Só o reprocessamento dos vídeos leva cerca de 30
minutos.

## `marcar_jogadas.py`

Ferramenta escrita durante este trabalho, que envolve o CourtSlicer do
repositório antigo. Em vez de marcar o tempo morto, marca-se com F o
**início e o fim de cada jogada**, que tem limites nítidos, e o script
inverte as marcações e escreve o CSV de cortes sozinho.

```sh
python3 marcar_jogadas.py \
    --videos "partidas_cortadas/Torneio 3X3 - LPB - 3" \
    --csv templates/cortes_internos_bola_em_jogo.csv
```

Abre os vídeos em fila, é retomável e idempotente, e fecha no fim do vídeo
uma marcação de início sem par. Esse último detalhe importa: sem ele, a
última jogada de 3 dos 6 jogos viraria corte, apagando 36, 16 e 5 segundos
de jogo real.

O lugar definitivo dele é a pasta `Corte_videos/` do repositório antigo. A
cópia aqui é só para o grupo poder usar enquanto o PR de lá não sai.

## Pendente

- [ ] Jogos 5 a 8 do `Torneio 3x3 - LPB - 2`, a outra metade da issue #4.
      Ainda não foram nem extraídos do vídeo bruto.
- [ ] Subir os 6 vídeos limpos para o Drive.
- [ ] Rotular à mão as 7 pausas com 45 segundos ou mais, hoje registradas
      como `sem_bola_em_jogo`. Esse campo vira dado de treino do
      classificador automático de tempo morto.
- [ ] Publicar os commits no repositório antigo e abrir o PR de lá, quando
      a permissão de escrita sair.
