$Config = "configs/smoke.yaml"
$stages = @("00_env_check", "01_manifests", "02_cache", "03_dedup", "04_train", "05_eval_fp32", "06_arm_a", "07_arm_b", "08_explain_internal", "09_faithfulness", "10_metrics_internal", "11_external", "12_stats")
$start = Get-Date
foreach ($s in $stages) {
    Write-Host "=== $s (SMOKE) ==="
    if ($s -eq "11_external") {
        python "scripts/$s.py" --config $Config --accept-check "ensaio"
    } else {
        python "scripts/$s.py" --config $Config
    }
    if ($LASTEXITCODE -ne 0) { Write-Host "Ensaio falhou em $s."; exit $LASTEXITCODE }
}
python scripts/99_bundle.py --stage final --config $Config
Write-Host ("Ensaio concluído em {0:N1} min." -f ((Get-Date) - $start).TotalMinutes)
