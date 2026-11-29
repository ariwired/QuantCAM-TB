# Pré-registro: QuantCAM-TB

Estabilidade do Grad-CAM entre CNNs FP32 e INT8 na triagem de tuberculose em radiografia de tórax.

Este documento fixa hipóteses, conjuntos, métricas e critérios antes de qualquer modelo ser treinado. A trava
(`PREREGISTRO.lock.json`, gerada por `scripts/prereg_lock.py`) registra o hash deste arquivo, a impressão digital
do código e os hashes dos manifestos e sorteios. O treino completo e o teste externo só rodam com a trava
conferindo. Qualquer mudança depois da trava exige uma trava nova e é declarada no artigo como desvio.

## 1. Objetivo

Quantificar a estabilidade do Grad-CAM entre modelos FP32 e INT8 na classificação de TB e compará-la com a
variabilidade de linha de base: entre sementes de treino (R1), entre amostras de calibração (R2) e sob ruído
de entrada de baixa amplitude (R3).

## 2. Hipóteses

Cada hipótese é uma previsão a ser testada, não um resultado presumido; o relatório apresenta também as refutadas.

| | Hipótese | Teste | Evidência que a refuta |
| --- | --- | --- | --- |
| P1 | O INT8 preserva a discriminação: a queda de AUROC é menor que 0,01 na maioria das arquiteturas, com exceções dependentes da arquitetura | ΔAUROC (INT8 − FP32) na validação interna, por arquitetura e calibração, média sobre sementes e repetições, IC 95% por bootstrap; não inferioridade se o limite inferior for maior que −0,01 | Queda maior que 0,01 em todas as arquiteturas |
| P2 | Acurácia preservada não implica explicação preservada: arquiteturas com ΔAUROC próximo de zero mostram similaridade FP32 × INT8 abaixo da faixa de ruído entre sementes | Wilcoxon pareado por imagem de 1 − Pearson (FP32 × INT8) contra R1 e contra R3; IEV com IC 95% | Similaridade FP32 × INT8 sempre dentro da faixa entre sementes (IEV contra R1 sem exceder 1) |
| P3 | O tamanho e a composição do conjunto de calibração alteram a similaridade além do ruído entre amostras repetidas | Contrastes de 1 − Pearson entre tamanhos (32 × 128, 128 × 512, 32 × 512) e entre composições de 32 (só não TB, só TB, balanceada) e a amostra aleatória de 32; Wilcoxon pareado; IEV contra R2 | Variação entre calibrações indistinguível do ruído entre repetições |
| P4 | A localização das lesões muda menos que a similaridade do mapa, e a mudança se concentra em lesões pequenas | Acerto do pico, IoU com as caixas e fração da massa nas caixas, FP32 × INT8, no total e por tercil de área da caixa; Wilcoxon pareado | Perda de localização igual em todos os tercis de área |
| P5 | A instabilidade é maior em Shenzhen e Montgomery que na validação interna | 1 − Pearson (FP32 × INT8), interno contra cada base externa; Mann-Whitney | Estabilidade igual ou maior no teste externo |

Correção de Holm dentro de cada hipótese. Tamanho de efeito como diferença de medianas com IC 95%.

## 3. Dados e divisões

- **Treino e teste interno:** TBX11K, apenas as listas oficiais de treino e validação (ou os JSON oficiais
  equivalentes). Treino: 3.000 saudáveis, 3.000 doentes sem TB, 600 TB. Validação: 800, 800, 200.
- **Desenvolvimento:** 15% estratificados por classe da lista de treino, semente 2026. Usado para parada
  antecipada, limiar e calibração do INT8.
- **Teste interno:** lista oficial de validação do TBX11K.
- **Teste externo:** Shenzhen (326 normais, 336 TB) e Montgomery (80 e 58), rodado uma única vez por arquitetura.
- **Tarefa:** binária, TB contra não TB (saudáveis mais doentes sem TB). Análise secundária: TB contra saudáveis.
- **Caixas:** categorias de TB ativa e latente; a categoria de TB incerta (só no teste do TBX11K) é descartada.
- **Imagens:** 512 × 512, tons de cinza replicados em 3 canais, normalização do ImageNet; escala pela
  profundidade real de bits; redimensionamento direto com interpolação de área.
- **Duplicatas:** hash perceptual (Hamming ≤ 8) confirmado por cosseno ≥ 0,95 de embeddings centrados e
  correlação de pixels ≥ 0,95; sai a imagem de treino ou desenvolvimento do par.

## 4. Modelos e treino

- **Escopo mínimo:** ResNet-50 e MobileNetV2. **Expansão:** DenseNet-121 e EfficientNet-B0, com o mesmo protocolo.
- Sementes 0, 1 e 2; pesos do ImageNet (torchvision).
- Um logit; `BCEWithLogitsLoss` com `pos_weight` = negativos / positivos do treino.
- AdamW, taxa 3e-4, decaimento 1e-4, cosseno com 1 época de aquecimento; até 30 épocas, parada após 5 sem
  melhora do AUROC do desenvolvimento.
- Aumento: rotação até 10°, translação até 5%, brilho e contraste ±10%, sem inversão.
- Precisão mista (bfloat16) só no treino. Avaliação, quantização e explicações em float32 estrito (sem TF32).
- **Limiar:** o maior com sensibilidade ≥ 90% no desenvolvimento, fixado uma vez e igual para FP32 e INT8.

## 5. Quantização

- **Braço A (simulado, PyTorch):** normalização incorporada às convoluções; pesos INT8 simétricos por canal
  em [−127, 127]; ativações INT8 assimétricas por tensor; bias int32; entrada e saída das convoluções
  quantizadas; saída da camada linear final em float; gradiente por passagem direta.
- **Braço B (ONNX Runtime 1.22, CPU):** QDQ estático com MinMax, mesmos tensores do braço A; modos B-emul
  (sem fusão de núcleos) e B-real (núcleos INT8 do processador).
- **Calibração (MinMax):** amostras aleatórias de 32, 128 e 512 imagens do desenvolvimento, cinco repetições
  cada; composições de 32 imagens (só não TB, só TB, balanceada 16 + 16), cinco repetições cada.
- **Braço B:** repetição 0 de cada tamanho aleatório, com as mesmas imagens do braço A.

## 6. Explicações e métricas

- **Grad-CAM** com alvo sempre no logit de TB. Camadas: ResNet-50 `layer4`; MobileNetV2 e EfficientNet-B0
  `features[-1]`; DenseNet-121 saída de `features` após a ReLU. Mapas guardados em 16 × 16, ampliados
  (bilinear) para 512 × 512 e normalizados para [0, 1] na hora da métrica.
- **Conjunto de explicação:** 200 TB da validação com caixa, 300 não TB da validação (150 saudáveis e
  150 doentes sem TB), 250 de Shenzhen (125 por rótulo) e os 138 de Montgomery; semente 2026.
- **Similaridade:** Pearson, SSIM (janela 7, `data_range = 1`) e IoU dos 20% mais ativos.
- **Referências de ruído:** R1, FP32 entre pares de sementes; R2, INT8 entre repetições da mesma calibração;
  R3, FP32 contra FP32 com ruído gaussiano de desvio 0,01 na imagem em [0, 1].
- **Localização** (TB da validação com caixa): acerto do pico, IoU dos 20% mais ativos com a união das caixas,
  fração da massa nas caixas.
- **Fidelidade:** deleção e inserção em 20 passos de 5%, pixels trocados pela imagem borrada (gaussiano,
  sigma 10 px), AUC pela regra do trapézio na probabilidade de TB; FP32 e INT8 (repetição 0 de cada tamanho).
- **Atalhos:** fração da massa do mapa numa moldura de 10% do lado, em cada lado.
- **Sanidade:** randomização em cascata do topo para a base em 100 imagens, FP32 e INT8 (128, repetição 0).

## 7. Estatística

- Medida por imagem; resumo por mediana; IC 95% por bootstrap de imagens com 2.000 reamostragens.
- **IEV:** mediana de (1 − Pearson) FP32 × INT8 dividida pela mesma mediana na referência (R1, R2 ou R3),
  pareado por imagem; o mapa é classificado como instável quando o IC 95% do IEV exclui 1.
- Margem de não inferioridade do AUROC: 0,01.
- **Estratos:** classe prevista igual ou diferente entre FP32 e INT8; tercis de confiança do FP32; classe
  verdadeira; subtipo de TB; tercis de área da caixa; base (interna, Shenzhen, Montgomery).
- Com três sementes não há teste inferencial entre sementes; relata-se a amplitude.

## 8. Verificações de validade (não são desfechos)

- Identidade do braço A com a quantização desligada: diferença ≤ 1e-4 × max(1, maior |logit|).
- Paridade ONNX FP32 × PyTorch: diferença ≤ 1e-3 × max(1, maior |logit|).
- Braço A × B-emul: mesmo número de tensores quantizados e escalas iguais até 1e-4 relativo;
  1 − ρ(A, B-emul) ≤ 0,10 × [1 − ρ(FP32, A)], com piso 1e-4. A × B-real é resultado, não verificação.
- Fidelidade do FP32 melhor que a de mapas aleatórios (deleção menor, inserção maior).
- Sanidade: mediana de Pearson contra o mapa original abaixo de 0,9 em todos os passos e abaixo de 0,5 no fim.

Verificação que falha marca `CHECK`; o teste externo só roda depois de o `CHECK` ser resolvido ou aceito com
motivo registrado.

## 9. Conjuntos travados

Hashes SHA-256 (fins de linha normalizados) de `runs/manifests/prereg_hashes.json`, preenchidos por
`scripts/prereg_lock.py`:

- `explain_set.csv`: 029efc3c1f0e2febc668eb4b951cca3adc28edd8194b33246ac1f6e4a858c0a5
- `calib_sets.csv`: 900d9db98b43b6ae453f7a968a199f631dc9a462d1a1578b0a413e46f9ea9230
- `tbx11k.csv`: bd71c3d13d34ca659d9f5429cb3968adbabd7e2e0ac6a410c698a2f383db76cb
- `shenzhen.csv`: 64da301e7a22af273c6b2dce518a1db8b7934fd3398e0a568ad5f8e58031fb24
- `montgomery.csv`: c410cc4f4a445c392c967c5ab751a3a75ab6a7a48f2618433b4d87254e7e2cc6
- Exclusões por duplicata: 45 (tbx11k / dev: 8, tbx11k / train: 37)

A configuração completa está em `configs/minimo.yaml` e `configs/completo.yaml`, na versão do código
registrada na trava.
