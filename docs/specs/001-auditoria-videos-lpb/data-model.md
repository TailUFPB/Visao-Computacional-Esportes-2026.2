# Data model

Fonte: path, bytes, sha256, duration, streams.
Corte: video,inicio,fim,motivo (compatibilidade CSV), sem sobreposição e duração >5 s.
Auditoria: start,end,reason,confidence,score_start,score_end,evidence_paths,description.
Cobertura: intervalos inspecionados, cadência de extração, pranchas efetivamente vistas,
regiões refinadas, dúvidas mantidas; proíbe alegar observar frames não vistos.
Saída: source_sha256, output_sha256, cuts, kept_intervals, duration, decode_log, join_checks.
