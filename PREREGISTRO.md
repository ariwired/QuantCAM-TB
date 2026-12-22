# Pré-registro: QuantCAM-TB

Estabilidade do Grad-CAM entre CNNs FP32 e INT8 na triagem de tuberculose em radiografia de tórax.

Este documento fixa hipóteses, conjuntos, métricas e critérios antes de qualquer modelo ser treinado. A seção 9
registra os hashes dos manifestos e sorteios gerados na rodada 1. Qualquer mudança de método depois do início
do treino é declarada no artigo como desvio.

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
  pareado por imagem; o mapa é classificado como instável quando o IC 95% do IEV exclui 1 (leitura corrigida
  na seção 10).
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

## 9. Conjuntos registrados

Hashes SHA-256 (fins de linha normalizados) de `runs/manifests/prereg_hashes.json`, da rodada 1:

- `explain_set.csv`: 029efc3c1f0e2febc668eb4b951cca3adc28edd8194b33246ac1f6e4a858c0a5
- `calib_sets.csv`: 900d9db98b43b6ae453f7a968a199f631dc9a462d1a1578b0a413e46f9ea9230
- `tbx11k.csv`: bd71c3d13d34ca659d9f5429cb3968adbabd7e2e0ac6a410c698a2f383db76cb
- `shenzhen.csv`: 64da301e7a22af273c6b2dce518a1db8b7934fd3398e0a568ad5f8e58031fb24
- `montgomery.csv`: c410cc4f4a445c392c967c5ab751a3a75ab6a7a48f2618433b4d87254e7e2cc6
- Exclusões por duplicata: 45 (tbx11k / dev: 8, tbx11k / train: 37)

A configuração completa está em `configs/minimo.yaml` e `configs/completo.yaml`; a versão do código que gerou
cada resultado fica registrada pela impressão digital em `env.json`.

## 10. Correções declaradas depois da execução (01/12/2026)

Feitas depois das rodadas 2 e 3, na revisão dos resultados, e ampliadas nas datas indicadas em cada item. São
declaradas aqui; o artigo cita as que afetam a leitura dos resultados. Os dados, os modelos, os mapas e os conjuntos não mudaram, e nenhum IEV, intervalo, valor p ou métrica de
desempenho já calculado muda (conferido refazendo o estágio 12 sobre o pacote final).

1. **Leitura do IEV.** A regra da seção 7 ("instável quando o IC exclui 1") também marcava como instável o IEV
   com IC todo abaixo de 1, que significa o oposto: o INT8 muda o mapa menos que a referência. A leitura passa a
   ser unilateral: instável quando o IC fica todo acima de 1, mais estável que a referência quando fica todo
   abaixo de 1 e indistinguível quando contém 1. É a leitura que a própria P2 já supunha ("IEV contra R1 sem
   exceder 1" a refuta).
2. **Sentido dos testes.** Os testes de Wilcoxon e Mann-Whitney são bilaterais; o resumo passa a separar os
   significativos pelo sentido do efeito, em vez de contá-los juntos.
3. **Acerto do pico (P4).** Para um desfecho 0/1, a diferença de medianas é quase sempre 0 [0; 0]. O tamanho de
   efeito passa a ser a diferença de médias (diferença de proporções) com IC por bootstrap. O valor de cada
   imagem é a média entre sementes e repetições, então as diferenças não se limitam a ±1, e o teste segue sendo o
   de Wilcoxon (uma versão anterior deste item o dizia equivalente ao de McNemar; nenhum valor p mudou). As demais métricas da P4 não mudam.
4. **Fidelidade.** Comparar cada modelo com o próprio mapa mistura a qualidade do mapa com a reação de cada
   modelo à imagem borrada. Acrescenta-se a avaliação dos mapas INT8 no modelo FP32 (os dois mapas no mesmo
   modelo) e o resultado é separado por classe verdadeira, além do total já previsto.
5. **Implementação do Grad-CAM.** O gradiente passa a vir de `torch.autograd.grad` em relação à ativação da camada
   alvo, sem gancho de tensor, o que elimina um vazamento de memória. Os mapas são idênticos, bit a bit, aos da
   implementação usada nas rodadas (conferido com os pesos reais, em FP32 e INT8 simulado).
6. **Modo B-real.** A divergência entre B-emul e B-real na CPU de execução (AVX2 sem VNNI) é atribuída à
   saturação em int16 do núcleo u8 × s8 do ONNX Runtime; com os mesmos pesos, código e versão do ONNX Runtime,
   numa CPU sem essa saturação os dois modos concordam (correlação dos logits ≥ 0,999). Os resultados do B-real
   são relatados como dependentes do processador, e não como o efeito do INT8 em geral.
7. **Mudança de domínio no teste externo (análise acrescentada, 05/12/2026).** O AUROC FP32 nas bases
   externas ficou perto ou abaixo do acaso (ResNet-50 em Shenzhen: 0,378). O pré-processamento externo não
   muda e o teste externo não é refeito; acrescenta-se só um diagnóstico descritivo
   (`report/dominio_externo.csv`), feito com o que os estágios 02 e 11 já gravaram: por arquitetura e base, a
   AUROC do logit médio das sementes, a AUROC da faixa de intensidade da imagem reduzida sozinha
   (`out_range`, de `manifests/bit_depths.csv`), a correlação do logit com essa faixa e com a proporção
   altura/largura da imagem original, e quantas imagens são retrato e paisagem. Na TBX11K a faixa sozinha separa
   as classes (AUROC 0,726); em Shenzhen o sentido se inverte (0,194), e na ResNet-50 o logit acompanha a faixa
   (correlação 0,48). Em Montgomery há imagens nas duas orientações, o redimensionamento para quadrado não
   preserva a proporção e o logit da ResNet-50 se correlaciona −0,66 com ela. O artigo relata isso como
   limitação de validade externa (atalho de aquisição), não como resultado da quantização.

Itens acrescentados em 22/12/2026, numa releitura do protocolo, do código e dos dados brutos. Nenhum número já
publicado muda.

8. **Piloto antes do registro.** Em 29/11/2026, das 13:28 às 13:32, a ResNet-50 FP32 foi treinada por 3 épocas só
   para medir a velocidade. O piloto não entra em nenhum resultado nem está no pacote. O texto completo deste
   protocolo entrou no Git às 17:03 (cf7b808), os hashes dos conjuntos às 17:36 (ec7c432) e a versão final às 17:52
   (f48dc45); o treino do estudo começou às 17:55. O código dos testes de P1 a P5, a margem de 0,01 e o desvio do
   ruído de R3 já estavam no repositório às 10:21 (e45edf4), antes do piloto, e não mudaram até f48dc45. Onde este
   documento diz "antes de qualquer modelo ser treinado", leia-se antes do primeiro treino completo.
9. **Semente da camada final.** Nas execuções publicadas, a camada de saída era criada antes de a semente ser
   fixada, e por isso os pesos iniciais dela não seguem a semente 0, 1 ou 2. Os três modelos de cada arquitetura
   continuam sendo treinos independentes e R1 segue válida; o que se perde é a repetição exata do treino. O código
   atual fixa a semente antes de criar o modelo (`new_model`, em `train.py`).
10. **Sobreposição em R2.** As amostras de calibração são sorteadas do mesmo conjunto de desenvolvimento e repetem
    imagens entre sorteios: em média 52% com 512 imagens, 37% só com tuberculose, 12% com 128, 11% na balanceada e
    4% com 32. Isso reduz a variação de R2 e infla o IEV contra ela, sobretudo nos dois primeiros casos.
11. **`CHECK` aceito antes do teste externo.** A verificação entre o braço A e o B-emul falhou em 3 das 18
    combinações, todas da ResNet-50. As pendências foram aceitas por prazo em 30/11/2026, sem revisão prévia, com o
    motivo gravado em `EXTERNAL_DONE`; a análise da causa veio depois (item 6).
12. **Versões do código.** Impressões digitais gravadas nos resultados publicados:

    | Impressão digital | O que gerou | Onde está o código |
    | --- | --- | --- |
    | `77d171359957` | manifestos e sorteios | não corresponde a nenhum commit |
    | `dd4a44d46c99` | treino FP32 e modelos INT8 | commits f48dc45 e 453333b |
    | `d203c1ea8453` | mapas, fidelidade, teste externo e pacotes | pasta `codigo_executado/` do pacote de entrega; difere da anterior só por um `store.clear()` em `cam.py` |

    As tabelas do estágio 12 não têm marcador próprio; vale a impressão digital do `bundle.json`.
13. **Análises exploratórias (estágio 13).** Não estavam previstas e foram feitas depois de ver os resultados, por
    isso não mudam o veredito de nenhuma hipótese. Usam só predições e tabelas da validação interna.
    - *Limiar refeito.* O limiar é escolhido em metade da validação e testado na outra, em 50 divisões. No braço A, a
      sensibilidade mediana volta a 0,89 nas duas redes, com especificidade mediana de 0,99 na ResNet-50 (0,95 a
      1,00 entre os modelos) e de 0,89 na MobileNetV2 (0,45 a 0,98).
    - *IEV por classe.* Nas 200 imagens com tuberculose, a MobileNetV2 com a amostra balanceada tem IEV contra R1 de
      1,38 [1,28; 1,46], acima de 1 nas três sementes. Na sobreposição dos 20% mais ativos o valor é 1,06 [1,02;
      1,11], acima de 1 com clareza em uma das três sementes, e no SSIM é 0,87. Com 512 imagens é 1,13 [1,05; 1,20],
      abaixo de 1 numa das sementes. Na ResNet-50, fica abaixo de 0,35 em todas as calibrações.
    - *Acerto do pico por semente, FP32.* ResNet-50: 0,40, 0,01 e 0,30; MobileNetV2: 0,02, 0,20 e 0,085. As caixas
      ocupam em média 9,8% da imagem, que é o acerto esperado de um ponto ao acaso.
    - *AUROC em faixas de intensidade parecida.* Dentro de cada quinto da faixa de intensidade, a AUROC do FP32 fica
      entre 0,97 e 1,00. A intensidade sozinha não explica o desempenho interno, mas isso não descarta outros
      atalhos de aquisição.
