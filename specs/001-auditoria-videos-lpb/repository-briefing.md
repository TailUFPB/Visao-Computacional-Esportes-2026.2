# Repository briefing — 2026-09-07

## Base e estado

Repositório de entrega: carlimmsantos/visao-computacional-3x3.
Branch real: feature/prep-video/joao-sarah; HEAD: f38b7a4.
Antes desta retomada já existiam: modificação de Corte_videos/.gitignore,
detectar_tempo_morto.py, cortes_internos_joao.csv e observacoes_jogos_joao.md não versionados.
Nenhuma dessas alterações foi sobrescrita. A inicialização adicionou .specify e skills
locais em .agents/skills. Nenhum worker foi despachado e não há runtime de execução criado.

## Fluxo observado (EXTRACTED)

Corte_videos/README.md → extrair_partidas.py e templates/partidas.csv → partidas_cortadas.
remover_trechos.py lê CSV por nome de fonte, calcula complemento, recodifica trechos,
concatena e copia partidas sem cortes. Procura recursivamente todos os MP4 do diretório;
para isolar esta entrega, entrada deve ser a subpasta do vídeo 3, não a pasta geral.
O script pode imprimir “Salvo” após falha de concatenação porque ignora o retorno;
a verificação deve decodificar saídas e conferir durações, sem confiar só no exit code.
Não há necessidade de alterar produto antecipadamente: geração pode ser verificada
pelas ferramentas existentes; qualquer correção de script requer contrato próprio.

## Dados confirmados

Os seis links da sessão correspondem aos seis arquivos locais por nome e tamanho.
Todos: AV1, 1280×720, 30 fps, áudio AAC. Não foi comparado checksum remoto.

| Jogo | Bytes | Duração (s) |
|---|---:|---:|
| 1 GUARANI/MANIACAS | 120821739 | 856.009002 |
| 2 GBA_KINGS/GUARANI | 137952215 | 889.005011 |
| 3 BOTAFOGO/BOTAFOGO_B | 147163891 | 926.019002 |
| 4 DYNAMITE/GUARANI | 130158814 | 897.000998 |
| 5 GUARANI/BOTAFOGO | 117510331 | 838.010000 |
| 6 GUARANI/BOTAFOGO (nome a conferir) | 110274775 | 936.020998 |

A pasta partidas_limpas estava vazia. Auditoria prévia tem 11 imagens pontuais e quatro
cortes em cortes_internos_joao.csv: insuficiente para comprovar revisão integral,
especialmente com o critério novo >5 s. Observações de uniformes são preliminares.

## Contratos e limites

partidas.csv contém outras partidas: preservar suas linhas.
cortes_internos.csv contém exemplos fictícios: não executar esse conteúdo como auditoria.
CSV João é material preliminar, não comprovação visual. Fonte do jogo 6 deve ser
preservada mesmo que o overlay justifique corrigir identificação da saída.
Destino Drive confirmado: 15YOSKSP0Mk9FFCk6YIpDnGTZhyWk_wnR, pasta
“Jogos do Torneio 3x3 (Liga Paraibana)”. Upload e verificação de permissão de escrita pendentes.
GitHub CLI autenticado; criação do PR e push ainda não executados.

## Verificações disponíveis

specify 1.0.3 instalado e inicializado; resolvers constitution/spec/checklist funcionam.
check-prerequisites --json --paths-only resolveu a feature por feature.json.
O campo BRANCH desse helper retorna 001-auditoria-videos-lpb; git branch --show-current
é a fonte do nome real: feature/prep-video/joao-sarah. Não confundir os dois.
ffmpeg, ffprobe, python3, gh e agentctl disponíveis. ffprobe leu as seis fontes sem erro.
Verificação de produto e revisão visual ainda não realizadas.

## Fronteiras recomendadas para o plano

Auditoria completa e evidência → revisão independente dos cortes → geração das seis
saídas e CSVs → revisão das saídas → integração separada → publicação autorizada e PR →
verificação consolidada. Só paralelizar auditorias com escopos e worktrees disjuntos.
Plano, contratos, prazos e custo serão definidos depois da aprovação da spec.
Risco principal: apagar ação válida ao confundir bola imóvel com bola morta.
