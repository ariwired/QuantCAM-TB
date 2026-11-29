#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/minimo.yaml}"
for s in 04_train 05_eval_fp32 06_arm_a 07_arm_b 08_explain_internal 09_faithfulness 10_metrics_internal 12_stats; do
  echo "=== $s ($CONFIG) ==="
  if ! python "scripts/$s.py" --config "$CONFIG"; then
    echo "Falhou em $s. Envie o comando, as últimas 50 linhas e runs/logs/$s.log."
    exit 1
  fi
done
if find runs -name CHECK | grep -q .; then
  echo "Terminou com CHECK (avise antes do teste externo):"
  find runs -name CHECK
else
  echo "Rodada concluída sem CHECK."
fi
