# Research

Decision: revisão temporal densa com frames, refinamento local e verificação independente.
Rationale: não há ferramenta nativa de análise de vídeo; imagens locais são observáveis.
Alternatives: detector de movimento sozinho não diferencia quadra secundária e bola morta.
Decision: usar FFmpeg existente, não instalar detector nem modificar pipeline.
Rationale: fontes e scripts já disponíveis; risco está na seleção temporal, não no encoder.
