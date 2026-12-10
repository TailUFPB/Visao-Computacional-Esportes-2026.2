# Rotula um jogo inteiro pelo processo novo, uma ferramenta por vez.
#
# Ordem:
#   1  varredura do jogo inteiro: marque cada arremesso (a) e rebote (e)
#   2  resultado dos arremessos: cesta ou erro (--outcome)
#   3  candidatos a rebote depois dos arremessos que NÃO foram cesta (automático)
#   4  clipes pendentes do jogo: arremesso / não / rebote / incerto
#   5  tipo dos arremessos antigos que ainda não têm (--type-review)
#   6  conferência: rebotes depois de cesta ou sem arremesso antes (só lista)
#   7  conferência: arremessos e rebotes marcados duas vezes (só lista)
#
# O resultado vem antes dos candidatos a rebote porque rebote só existe
# depois de arremesso que ERROU: depois de uma cesta, no 3x3, o outro time
# pega a bola embaixo da cesta para sair jogando, e isso é "não".
#
# Tudo é salvo a cada rótulo: pode fechar uma ferramenta (q) a qualquer hora.
# Para retomar do meio, use -Desde. A varredura continua de onde parou.
#
# Uso (dentro de backend\ai):
#   .\scripts\rotular_jogo.ps1 -Jogo LPB1_Jogo11
#   .\scripts\rotular_jogo.ps1 -Jogo LPB3_Jogo5a -Desde 2
#   .\scripts\rotular_jogo.ps1 -Jogo LPB1_Jogo11 -Anotador joao

param(
    [Parameter(Mandatory = $true)][string]$Jogo,
    [string]$Anotador = "carlos",
    [ValidateRange(1, 7)][int]$Desde = 1
)

$etapas = @(
    @{ N = 1; Nome = "Varredura: marque arremessos (a) e rebotes (e)";
       Args = @("scripts/annotate_game_shots.py", "--annotator", $Anotador, "--game", $Jogo) },
    @{ N = 2; Nome = "Resultado dos arremessos: cesta ou erro";
       Args = @("scripts/annotate_shot_outcomes.py", "--annotator", $Anotador, "--outcome", "--game", $Jogo) },
    @{ N = 3; Nome = "Candidatos a rebote depois dos arremessos que erraram (automático)";
       Args = @("scripts/shot_dataset.py", "mine-rebounds", "--games", $Jogo) },
    @{ N = 4; Nome = "Clipes pendentes: a arremesso, n não, e rebote, u incerto";
       Args = @("scripts/annotate_shot_clips.py", "--annotator", $Anotador, "--game", $Jogo) },
    @{ N = 5; Nome = "Tipo dos arremessos (arremesso, bandeja, enterrada, lance livre)";
       Args = @("scripts/annotate_shot_outcomes.py", "--annotator", $Anotador, "--type-review", "--game", $Jogo) },
    @{ N = 6; Nome = "Conferência dos rebotes (depois de cesta ou sem arremesso antes)";
       Args = @("scripts/shot_dataset.py", "audit-rebounds", "--games", $Jogo) },
    @{ N = 7; Nome = "Conferência de duplicatas (o mesmo arremesso ou rebote em duas caixas)";
       Args = @("scripts/shot_dataset.py", "audit-duplicates", "--games", $Jogo) }
)
$ultima = $etapas.Count

foreach ($etapa in $etapas) {
    if ($etapa.N -lt $Desde) { continue }
    Write-Host ""
    Write-Host "=== $Jogo · etapa $($etapa.N) de $ultima · $($etapa.Nome) ===" -ForegroundColor Cyan
    & uv run python @($etapa.Args)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "A etapa $($etapa.N) terminou com erro. Corrija e retome com: -Desde $($etapa.N)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    if ($etapa.N -lt $ultima) {
        $resposta = Read-Host "Etapa $($etapa.N) pronta. Enter segue para a $($etapa.N + 1); s sai"
        if ($resposta -eq "s") {
            Write-Host "Parado. Para continuar: .\scripts\rotular_jogo.ps1 -Jogo $Jogo -Desde $($etapa.N + 1)"
            exit 0
        }
    }
}
Write-Host ""
Write-Host "$Jogo completo. Se as etapas 6 e 7 listaram algo, revise com os comandos que elas mostraram." -ForegroundColor Green
