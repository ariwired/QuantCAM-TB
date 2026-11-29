# Pré-registro

Rascunho. Completar antes de gerar a trava (`python scripts/prereg_lock.py`); depois da trava este arquivo não muda.
A trava (`PREREGISTRO.lock.json`) registra o hash deste arquivo, a impressão digital do código e os hashes abaixo.

## Hipóteses

P1 a P5, como no pré-projeto (seção 5), com a evidência que refutaria cada uma.

## Margens e limites

- Margem de não inferioridade do AUROC: 0,01.
- Ruído R3: gaussiano, desvio 0,01 na imagem em [0, 1], antes da normalização.
- Verificação do braço A contra o B-emul: mesmo número de tensores quantizados e escalas iguais até 1e-4 relativo;
  1 − ρ(A, B-emul) ≤ 0,10 × [1 − ρ(FP32, A)], com piso 1e-4.

## Conjuntos e sementes

- Sementes de treino: 0, 1, 2. Semente da divisão: 2026.
- Hashes (de `runs/manifests/prereg_hashes.json`):
  - `explain_set.csv`: 
  - `calib_sets.csv`: 
  - `tbx11k.csv`, `shenzhen.csv`, `montgomery.csv`: 
- Exclusões por duplicata: 

## Métricas e análise

Como em `configs/minimo.yaml` e `configs/completo.yaml` na versão do código registrada na trava.
