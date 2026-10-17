# Implementation Plan: Auditoria LPB >5 segundos

**Branch**: feature/prep-video/joao-sarah | **Date**: 2026-09-07 | **Spec**: [spec.md](spec.md), v2 aprovada

## Summary

Revisar seis fontes, produzir listas de cortes com evidência, revisar independentemente,
integrar apenas listas aprovadas e gerar seis MP4 verificados. Entrega local primeiro,
conforme ordem atual; upload e PR permanecem etapa posterior do objetivo original.

## Technical Context

Python 3.14.3, FFmpeg/ffprobe 9.0.1, macOS, arquivos locais. Fontes AV1/AAC 720p30.
Escala: 89 minutos em seis vídeos; sem mudanças de produto ou dependências externas.
Contato visual: extrair sequência temporal cobrindo toda a duração a 1 fps, em pranchas
legíveis e ordenadas. Inspecionar todas as pranchas, não apenas imagens pontuais do
detector. Refinar pausas candidatas e limites com frames a 5–10 fps e imagens 1280×720.
Se sequência não resolver ação/bola, preservar e registrar dúvida. Não alegar reprodução
contínua quando a evidência for revisão de sequência de frames. A cobertura deve indicar
cadência, extensão total observada e regiões refinadas. Pranchas com 1 fps podem servir
somente à cobertura temporal sistemática, completando a análise das regiões de possível pausa com 2 fps ou mais.

## Constitution Check

Fontes somente leitura; CSVs legados preservados. Sem vídeos no Git. Toda remoção
rastreável. Revisão independente antes de renderizar. Saídas decodificadas integralmente,
durações e junções conferidas. Pass antes e após desenho, sem exceções.

## Project Structure

- specs/001-auditoria-videos-lpb/: artefatos SDD e evidência de gates.
- Corte_videos/auditoria_5s/jogoN/: cuts.csv, audit.json, observations.md, coverage.json.
- Corte_videos/partidas_limpas/LPB_5s/: seis saídas finais; arquivo fonte nunca sobrescrito.
- Corte_videos/revisao_joao/5s/jogoN/: frames/pranchas locais ignorados pelo Git.
- .agents/workflow/: coordenador somente, contratos/runtime/eventos.
- Worktrees exclusivas fora da raiz para cada par de jogos e para integração.

## Phases and Contracts

1. Três workers isolados auditam respectivamente jogos 1–2, 3–4 e 5–6. Cada worker
   entrega CSV por jogo, auditoria, cobertura e observações; um commit por par. Não renderiza
   antes da aprovação da auditoria. Timeout de 90 min por tentativa, máximo três tentativas.
2. Reviewer independente verifica listas e evidência visual; pode recusar intervalos
   incertos. Integrador separado consolida somente commits aprovados em branch de entrega.
3. Três tarefas de renderização, uma por par, dependem de seus cortes integrados.
   Reutilizar remover_trechos.py ou comandos FFmpeg equivalentes sem alterar código de
   produto. H.264 CRF 18–20, preset fast, AAC, 1280×720 30fps. Nenhum corte por keyframe.
   Saídas temporárias exclusivas; nomes jogo6 corrigidos somente com evidência.
4. Reviewer independente confere decodificação completa, metadados, cálculo de duração
   (tolerância SC-003) e imagens antes/depois de cada junção. Integrador copia saídas
   aprovadas e registra SHA256 consolidado. Fonte e saída têm hashes no manifesto.
5. Coordenador entrega links locais aos seis arquivos. Tarefa posterior faz Drive/PR
   com leitura de confirmação, sem alegar conclusão global antes disso.

## Verification and Failure Handling

ffprobe JSON de cada fonte/saída; ffmpeg -v error -i SAIDA -f null - para decodificação.
Validar CSV: início >=0, fim <= duração, fim-início >5, sem sobreposições, nomes exatos.
Auditoria registra limites observados, evidência, placares ou ilegivel e incertezas.
Maior proteção é não remover ação com bola viva. Registrar perdas de cobertura como
bloqueio da aceitação, nunca inventar observação. Falha externa não é retry automático.
Custo por tentativa: reportar tokens/USD se a ferramenta expuser; caso contrário null
com duração e resultado, sem inventar custo zero. Retrabalho vinculado inclui parecer.

## Complexity Tracking

Sem mudança de produto. Três pares reduzem coordenação sem compartilhar caminhos.
