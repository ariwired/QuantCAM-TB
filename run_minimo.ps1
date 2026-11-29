param([string]$Config = "configs/minimo.yaml")

$stages = @("04_train", "05_eval_fp32", "06_arm_a", "07_arm_b", "08_explain_internal", "09_faithfulness", "10_metrics_internal", "12_stats")
foreach ($s in $stages) {
    Write-Host "=== $s ($Config) ==="
    python "scripts/$s.py" --config $Config
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Falhou em $s (código $LASTEXITCODE). Envie o comando, as últimas 50 linhas e runs/logs/$s.log."
        exit $LASTEXITCODE
    }
}
$checks = Get-ChildItem -Path "runs" -Recurse -Filter "CHECK" -ErrorAction SilentlyContinue
if ($checks) {
    Write-Host "Terminou com CHECK (avise antes do teste externo):"
    $checks | ForEach-Object { Write-Host $_.FullName }
} else {
    Write-Host "Rodada concluída sem CHECK."
}
