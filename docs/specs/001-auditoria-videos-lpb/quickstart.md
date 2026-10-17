# Validation guide

Pré-requisitos: ffmpeg, ffprobe, Python; seis MP4 em Corte_videos/partidas_cortadas/Torneio 3X3 - LPB - 3.
1. Conferir hashes, cobertura e cuts.csv por jogo contra a fonte e audit.json.
2. Para cada saída: ffprobe -v error -show_format -show_streams -of json ARQUIVO.
3. Decodificar: ffmpeg -v error -i ARQUIVO -f null -; saída 0 sem erros.
4. Conferir duração fonte menos soma dos cortes e tolerância SC-003.
5. Rever todas as junções e leitura do placar na fonte; jogo válido não pode ser removido.
6. Conferir seis arquivos e hashes no manifesto final; upload e PR têm confirmação própria.
