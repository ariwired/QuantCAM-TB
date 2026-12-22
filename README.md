# QuantCAM-TB: CNNs quantizadas (INT8) e estabilidade do Grad-CAM na triagem de tuberculose em raio-X de tórax

Código e protocolo do estudo. O QuantCAM-TB treina redes convolucionais em ponto flutuante de 32 bits (FP32), quantiza cada uma para inteiros de 8 bits (INT8) e mede o que muda no desempenho, no limiar de triagem e no mapa de explicação mostrado ao profissional.

## O problema

A tuberculose voltou a ser, em 2023, a principal causa de morte por um único agente infeccioso, com cerca de 10,8 milhões de pessoas adoecidas (World Health Organization, 2024). Desde 2021, a Organização Mundial da Saúde recomenda a detecção assistida por computador na leitura de radiografias de tórax para triagem de pessoas com 15 anos ou mais, inclusive em substituição ao leitor humano (World Health Organization, 2021). Os serviços que mais precisam dessa triagem costumam ter poucos radiologistas e conexão instável, e por isso convém executar o modelo no próprio aparelho.

Em hardware limitado, isso quase sempre exige quantização: pesos e ativações passam de FP32 para INT8, em geral com pouca perda de acurácia (Jacob *et al.*, 2018). Junto com a probabilidade de tuberculose, o profissional costuma ver o Grad-CAM, um mapa de calor que destaca as regiões da imagem que mais pesaram na decisão (Selvaraju *et al.*, 2017).

O modelo é validado em FP32 e entregue em INT8. Nessa troca, a acurácia pode ficar igual e outras duas coisas mudarem:

- O mapa. Há trabalhos que comparam mapas antes e depois da quantização (Kerkouri *et al.*, 2024; Rabbi; Farabe; Rahman, 2026; Angelakis, 2026), mas sem medir quanto o mapa já varia entre dois modelos equivalentes. Como mapas desse tipo mudam muito com perturbações pequenas na entrada (Ghorbani; Abid; Zou, 2019), uma correlação de 0,8 entre o mapa FP32 e o INT8 pode ser muito ou pouco.
- O limiar. A quantização pós-treino pode piorar a calibração das probabilidades, ou seja, a correspondência entre elas e a frequência real dos casos (Ozdemir; Li, 2026). Se os escores descem, o limiar escolhido no FP32 passa a deixar casos de tuberculose sem sinalização, mesmo com a mesma área sob a curva ROC (AUROC).

## O que o protótipo resolve

O protótipo é o pipeline deste repositório. Ele treina os modelos de triagem, gera as versões INT8 e responde a quatro perguntas que precisam de resposta antes de o modelo ir para o aparelho. O estudo aplicou o pipeline à ResNet-50 (He *et al.*, 2016) e à MobileNetV2 (Sandler *et al.*, 2018), com três sementes de treino cada.

| Pergunta | Como o pipeline mede | O que o estudo encontrou (validação interna) |
| --- | --- | --- |
| O INT8 ainda separa quem tem tuberculose? | variação da AUROC, com margem de 0,01, em 90 modelos INT8 simulados por rede (3 sementes × 6 tipos de amostra de calibração × 5 sorteios) | ficaram na margem 85 dos 90 da ResNet-50 e 7 dos 90 da MobileNetV2 |
| O limiar de triagem continua valendo? | sensibilidade no limiar fixado no FP32 | caiu de cerca de 0,87 para medianas de 0,61 a 0,77 na ResNet-50 (de 0,17 a 0,91 entre os 90 modelos) e de 0,03 a 0,50 na MobileNetV2, conforme a amostra de calibração. Refeito em metade da validação e testado na outra, voltou a 0,89, com especificidade mediana de 0,99 na ResNet-50 e 0,89 na MobileNetV2, em que chega a cair a 0,45 (análise exploratória) |
| O mapa mudou mais do que já mudaria sem quantizar? | índice de excesso de variação (IEV) | mudou mais que entre amostras de calibração e menos que entre sementes de treino (na MobileNetV2 com a amostra balanceada, sem diferença clara em relação às sementes). Só nas 200 imagens com tuberculose, duas das seis calibrações da MobileNetV2 mudaram o mapa mais que a troca de semente: a balanceada (IEV de 1,38) e, com efeito menor e em só duas das três sementes, a de 512 imagens (IEV de 1,13). A análise é exploratória |
| A simulação vale para o processador de destino? | o mesmo INT8 no ONNX Runtime, em modo emulado (arredonda, mas calcula em ponto flutuante) e real (calcula em INT8) | o emulado acompanhou a simulação (correlação de 0,974 a 0,999), embora 3 das 18 verificações tenham falhado no critério de concordância; o real, numa CPU sem VNNI (instruções próprias para INT8), não acompanhou (0,56 a 0,87) |

A calibração da quantização, que é outra coisa, passa algumas imagens pelo modelo para medir a faixa de valores das ativações. A mudança entre dois mapas é 1 menos a correlação de Pearson entre eles. O IEV divide a mudança entre FP32 e INT8 pela que o mesmo mapa sofre por outro motivo: outra semente de treino (R1), outra amostra de calibração (R2) ou ruído leve na imagem (R3). Acima de 1, o INT8 muda o mapa mais que a referência.

Para quem implanta, o estudo indica rever o limiar depois de quantizar e validar o modelo no processador em que ele vai rodar. A diferença do modo real vem da saturação de somas em 16 bits nas CPUs x86-64 sem VNNI, limitação documentada pelo ONNX Runtime (2026). Com os mesmos pesos e o mesmo código, numa CPU sem essa saturação, os dois modos concordaram (correlação de pelo menos 0,999). Para testar uma CPU em segundos, sem dados nem modelo, rode `python scripts/sonda_saturacao_int8.py`: o código de saída é 0 sem saturação, 1 com saturação e 2 se o núcleo INT8 não foi usado.

Esses resultados têm limites. Dois modelos FP32 igualmente bons, de sementes diferentes, já deram mapas pouco parecidos (correlação mediana de 0,26 na ResNet-50), então mudar menos que isso não garante a explicação. A localização é fraca já no FP32: o pico do mapa cai na lesão em 40%, 1% e 30% das imagens nas três sementes da ResNet-50 e em 10% na média da MobileNetV2, o mesmo que um ponto ao acaso, porque as caixas ocupam em média 9,8% da imagem. No teste externo, o próprio FP32 não generalizou: em Shenzhen, a AUROC por semente ficou entre 0,32 e 0,48 na ResNet-50 e entre 0,48 e 0,83 na MobileNetV2; em Montgomery, entre 0,56 e 0,74 nas duas. Na ResNet-50, a causa provável é um atalho de aquisição das imagens: o escore acompanha a faixa de intensidade, que separa as classes na TBX11K e se inverte em Shenzhen. Na MobileNetV2, essa relação não apareceu. Também em Shenzhen, o IEV da MobileNetV2 contra a troca de semente passou de 1 em 5 das 6 calibrações (1,06 a 1,85). O atalho põe em dúvida a própria validação interna: dentro de cada quinto da faixa de intensidade a AUROC segue entre 0,97 e 1,00, ou seja, essa faixa sozinha não explica o resultado, mas outros traços da aquisição ainda podem pesar. Por fim, os intervalos e os testes tomam as imagens como unidades e não incluem a variação entre as três sementes, o que superestima a certeza. O código serve para avaliar modelos, e não para diagnosticar pacientes.

## Arquitetura

![Arquitetura do QuantCAM-TB em quatro etapas: dados, treino FP32, quantização INT8 em dois braços e avaliação das hipóteses P1 a P5; embaixo, o protocolo do estudo, com as hipóteses e a estatística](docs/figuras/arquitetura.png)

A "seção 4" citada na figura é a de Resultados do artigo; o atalho de aquisição está resumido acima, no fim de "O que o protótipo resolve". A figura liga a calibração ao braço A, mas o braço B usa as mesmas amostras.

1. Dados. A TBX11K (Liu *et al.*, 2020) fornece treino, desenvolvimento e validação interna. Shenzhen e Montgomery (Jaeger *et al.*, 2014) ficam para o teste externo, rodado uma única vez por arquitetura.
2. Treino FP32. Cada arquitetura é treinada com três sementes a partir dos pesos do ImageNet. O limiar é fixado no desenvolvimento, em 90% de sensibilidade, e não muda mais.
3. Quantização INT8. A calibração usa o mínimo e o máximo das ativações em amostras aleatórias de 32, 128 e 512 imagens e em amostras de 32 com composição fixa (só sem tuberculose, só com tuberculose e balanceada). O braço A simula o INT8 em PyTorch e mantém o gradiente, o que permite calcular o Grad-CAM. O braço B executa o mesmo INT8 no ONNX Runtime, em CPU, para uma amostra de cada tamanho, e só devolve as saídas.
4. Avaliação. Mede discriminação (P1), similaridade dos mapas (P2 e P3), localização e fidelidade (P4) e teste externo (P5).

As hipóteses testadas são cinco:

| | Previsão | Resultado |
| --- | --- | --- |
| P1 | A queda de AUROC no INT8 fica abaixo de 0,01 na maioria das arquiteturas | só valeu na ResNet-50 |
| P2 | O mapa muda além da variação entre sementes, mesmo com AUROC preservada | refutada na ResNet-50; na MobileNetV2, a premissa de AUROC preservada não vale |
| P3 | Tamanho e composição da amostra de calibração mudam o mapa além da variação entre repetições | apoiada: os 36 contrastes entre calibrações foram significativos, mas o teste usa a média das repetições e não compara com a variação entre elas |
| P4 | A localização muda menos que o mapa, e mais em lesões pequenas | inconclusiva quanto ao tamanho da lesão |
| P5 | A instabilidade é maior nas bases externas | inconclusiva, porque o FP32 não generalizou |

### Decisões tomadas depois dos resultados

Nenhuma delas muda um IEV, um intervalo ou um valor p já calculado, mas todas importam para ler os números:

- Leitura do IEV. A regra inicial chamava de instável todo IEV com intervalo que excluísse 1, inclusive abaixo de 1, que significa o contrário. A regra atual só chama de instável o intervalo todo acima de 1.
- Resumo dos testes. Os testes são bilaterais e passaram a ser contados por sentido do efeito. No acerto do pico, o tamanho de efeito passou a ser a diferença de médias, porque a diferença de medianas era quase sempre zero.
- Análises acrescentadas. O diagnóstico do teste externo, a fidelidade dos mapas INT8 no modelo FP32 e o estágio 13 não estavam no plano inicial.
- Verificação entre os braços. As 3 falhas, todas da ResNet-50, foram aceitas por prazo antes do teste externo; a causa foi analisada depois.
- Amostras de calibração repetidas. Os sorteios repetem imagens entre si (52% em média com 512 imagens e 37% só com tuberculose), o que infla o IEV contra R2.
- Semente da última camada. Nos modelos do estudo, os pesos iniciais dela não seguem a semente. O código atual corrige isso, e por isso um novo treino não repete os mesmos números com exatidão.

### Como as partes se comunicam

Cada estágio é um script de `scripts/`, e um estágio só conversa com o outro por arquivos na pasta `runs/`. Por isso a execução pode ser interrompida e retomada: o estágio pula o que já terminou, e o treino continua do último checkpoint.

| Estágio | Lê | Grava |
| --- | --- | --- |
| `00_env_check` | GPU, CPU e versões da máquina | `env_check.json` |
| `01_manifests` | listas e anotações oficiais das bases | `manifests/<base>.csv` |
| `02_cache` | manifestos e imagens originais | cache `uint8` de 512 × 512 e `manifests/bit_depths.csv` |
| `03_dedup` | manifestos e cache | exclusões por duplicata, `calib_sets.csv` e `explain_set.csv` |
| `04_train` | manifesto e cache | `fp32/<modelo>/best.pt` |
| `05_eval_fp32` | `best.pt` | `threshold.json` e predições FP32 |
| `06_arm_a` | `best.pt`, `calib_sets.csv` e `threshold.json` | `int8/A/<execução>/scales.json` e predições |
| `07_arm_b` | os mesmos três arquivos e as escalas e predições do braço A | modelos ONNX, predições nos dois modos e `agreement.json` |
| `08_explain_internal` | `best.pt`, `scales.json` e `explain_set.csv` | `maps/<execução>/internal.npz` |
| `09_faithfulness` | mapas e modelos | curvas de deleção e inserção |
| `10_metrics_internal` | mapas, caixas de lesão e modelos | tabelas de similaridade, localização e sanidade |
| `11_external` | modelos, escalas e limiar já fixados | predições, mapas e tabelas externas |
| `12_stats` | todas as tabelas e predições | `report/`, com um CSV por análise e o `resumo.md` |
| `13_exploratorio` (opcional) | predições, tabelas e manifestos da validação interna | `report/exploratorio/`, com as análises feitas depois dos resultados |
| `99_bundle` | `runs/` | `.zip` com os resultados, sem pesos, cache nem imagens originais (inclui miniaturas de radiografias para conferência) |

Quatro mecanismos mantêm os estágios coerentes:

- O limiar é gravado uma vez em `threshold.json`, e todos os modelos INT8 usam o mesmo valor.
- Os dois braços calibram com as mesmas imagens de `calib_sets.csv`. O estágio 07 compara as escalas e as saídas dos dois antes de aceitar a simulação.
- Marcadores indicam o estado de cada pasta. `DONE` diz que a etapa terminou, `CHECK` acusa uma verificação que falhou e impede o teste externo até haver um motivo registrado, e `EXTERNAL_DONE` impede repetir o teste externo sem justificativa.
- Os estágios gravam a impressão digital (SHA-256) do código em `env.json` e nos marcadores. O relatório do estágio 12 não tem marcador próprio; para ele, vale a impressão digital gravada no `bundle.json` do pacote.

### Onde está cada parte no código

| Parte | Estágios | Módulos em `src/quantcam/` |
| --- | --- | --- |
| Dados | 01 a 03 | `data.py` (manifestos, cache e sorteios), `dedup.py` (duplicatas) |
| Treino e avaliação FP32 | 04 e 05 | `models.py`, `train.py`, `evaluate.py`, `seed.py` (sementes e float32 estrito) |
| Braço A (INT8 simulado) | 06 | `fakequant.py` |
| Braço B (ONNX Runtime) | 07 | `onnx_int8.py` |
| Mapas Grad-CAM | 08 e 11 | `cam.py`, `explain.py` |
| Medidas dos mapas | 09 a 11 | `metrics_maps.py`, `pairs.py`, `faithfulness.py`, `sanity.py` |
| Estatística e relatório | 12 | `stats.py`; as tabelas e o resumo ficam em `scripts/12_stats.py` |
| Análises exploratórias | 13 | `exploratory.py` |
| Apoio | todos | `config.py`, `cli.py`, `io.py`, `layout.py` (pastas de `runs/`), `guard.py` (impressão digital), `log.py`, `oom.py` |

## Como reproduzir

O treino, a quantização e os mapas do estudo rodaram numa RTX 5060 (8 GB) com um Ryzen 7 5700X, sem VNNI. A conferência do modo real num processador com VNNI foi feita num notebook com Core i5-12450HX e RTX 3050 (6 GB).

São necessários Python 3.11 ou 3.12, uma GPU NVIDIA com suporte a CUDA 12.8 e 30 GB livres em disco. No PowerShell:

```powershell
git clone https://github.com/ariwired/QuantCAM-TB.git
cd QuantCAM-TB
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy configs\paths.example.yaml configs\paths.yaml   # edite com as pastas dos dados e do cache
```

Se o Windows bloquear os scripts `.ps1`, rode antes `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

A TBX11K está na [página do projeto](https://mmcheng.net/tb/). `python scripts/download_nlm.py D:/dados` baixa Shenzhen e Montgomery do servidor da NLM.

| Passo | Comando |
| --- | --- |
| 1. Ambiente, manifestos, cache e duplicatas | `python scripts/00_env_check.py --config configs/minimo.yaml` e, com o mesmo argumento, `01_manifests.py`, `02_cache.py` e `03_dedup.py`. Para conferir se os sorteios são os do estudo, compare `runs/manifests/set_hashes.json` com os valores abaixo da tabela |
| 2. Treino, quantização, mapas e estatística interna (uma noite numa RTX 5060) | `.\run_minimo.ps1` (no Linux, `bash run_minimo.sh`) |
| 3. Teste externo, uma única vez, e relatório final | `python scripts/11_external.py --config configs/minimo.yaml` e `python scripts/12_stats.py --config configs/minimo.yaml`. Se o passo 2 terminar com `CHECK`, o `11_external.py` para; leia o motivo no arquivo indicado e, para seguir, acrescente `--accept-check "<motivo>"`. No estudo isso aconteceu, pelas 3 verificações que falharam |
| 4. Análises exploratórias, opcional (não calcula na GPU, mas o script exige CUDA disponível) | `python scripts/13_exploratorio.py --config configs/minimo.yaml` |

Hashes SHA-256 dos conjuntos do estudo, com 45 imagens excluídas por duplicata:

```text
explain_set.csv  029efc3c1f0e2febc668eb4b951cca3adc28edd8194b33246ac1f6e4a858c0a5
calib_sets.csv   900d9db98b43b6ae453f7a968a199f631dc9a462d1a1578b0a413e46f9ea9230
tbx11k.csv       bd71c3d13d34ca659d9f5429cb3968adbabd7e2e0ac6a410c698a2f383db76cb
shenzhen.csv     64da301e7a22af273c6b2dce518a1db8b7934fd3398e0a568ad5f8e58031fb24
montgomery.csv   c410cc4f4a445c392c967c5ab751a3a75ab6a7a48f2618433b4d87254e7e2cc6
```

O passo a passo em três rodadas, com o que conferir e o que fazer em caso de erro, está em [docs/guia_de_execucao.md](docs/guia_de_execucao.md). O guia foi escrito para a máquina do estudo: quem clonou o repositório pode ignorar o zip, os envios e as esperas por mensagem.

Para quem mantém o código:

- `pytest` roda os testes com bases falsas, em CPU.
- `.\run_smoke.ps1` ensaia todos os estágios com um subconjunto da TBX11K e um "externo" falso, sem tocar Shenzhen e Montgomery. As saídas vão para `runs_smoke/`.
- `python scripts/make_release.py` gera em `dist/` o zip do código para a máquina de execução.

## Como citar

Se este trabalho ou o código forem úteis para você, cite assim (ABNT):

> LEÃO, A. R. P.; SILVA, D. L. da. **QuantCAM-TB**: CNNs quantizadas (INT8) e estabilidade do Grad-CAM na triagem de tuberculose em raio-X de tórax. *[S. l.]*, 2026. Disponível em: <https://github.com/ariwired/QuantCAM-TB>. Acesso em: dia mês ano.

Em BibTeX:

```bibtex
@misc{leao2026quantcamtb,
  author       = {Leão, Arianny Raphaelly Paiva and Silva, Diogo Lopes da},
  title        = {{QuantCAM-TB}: {CNNs} quantizadas ({INT8}) e estabilidade do {Grad-CAM} na triagem de tuberculose em raio-X de tórax},
  year         = {2026},
  howpublished = {\url{https://github.com/ariwired/QuantCAM-TB}}
}
```

Quem usar as radiografias deve citar também as bases originais: TBX11K (Liu *et al.*, 2020) e Shenzhen e Montgomery (Jaeger *et al.*, 2014), que estão nas [referências](#referências).

## Licença

O código e a documentação deste repositório estão sob a [licença MIT](LICENSE): podem ser usados, modificados e redistribuídos, desde que o aviso de autoria seja mantido. A licença não cobre as radiografias, que não são distribuídas aqui. A TBX11K, Shenzhen e Montgomery seguem os termos de quem as publicou.

# Referências

ANGELAKIS, A. qZACH-ViT: quantization-aware intrinsic explanations with recursive attribution-stabilized optimization. **arXiv**, 2026. DOI: [10.48550/arXiv.2607.15421](https://doi.org/10.48550/arXiv.2607.15421).

GHORBANI, A.; ABID, A.; ZOU, J. Interpretation of neural networks is fragile. **Proceedings of the AAAI Conference on Artificial Intelligence**, *[s. l.]*, v. 33, n. 1, p. 3681-3688, 2019. DOI: [10.1609/aaai.v33i01.33013681](https://doi.org/10.1609/aaai.v33i01.33013681).

HE, K. *et al.* Deep residual learning for image recognition. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2016, Las Vegas. **Proceedings** [...]. Piscataway: IEEE, 2016. p. 770-778. DOI: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

JACOB, B. *et al.* Quantization and training of neural networks for efficient integer-arithmetic-only inference. *In*: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2018, Salt Lake City. **Proceedings** [...]. Piscataway: IEEE, 2018. p. 2704-2713. DOI: [10.1109/CVPR.2018.00286](https://doi.org/10.1109/CVPR.2018.00286).

JAEGER, S. *et al.* Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. **Quantitative Imaging in Medicine and Surgery**, *[s. l.]*, v. 4, n. 6, p. 475-477, 2014. DOI: [10.3978/j.issn.2223-4292.2014.11.20](https://doi.org/10.3978/j.issn.2223-4292.2014.11.20).

KERKOURI, M. A. *et al.* Quantization effects on neural networks perception: how would quantization change the perceptual field of vision models? **arXiv**, 2024. DOI: [10.48550/arXiv.2403.09939](https://doi.org/10.48550/arXiv.2403.09939).

LIU, Y. *et al.* Rethinking computer-aided tuberculosis diagnosis. *In*: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2020, Seattle. **Proceedings** [...]. Piscataway: IEEE, 2020. p. 2643-2652. DOI: [10.1109/CVPR42600.2020.00272](https://doi.org/10.1109/CVPR42600.2020.00272).

ONNX RUNTIME. **Quantize ONNX models**. *[S. l.]*, 2026. Disponível em: <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>. Acesso em: 30 nov. 2026.

OZDEMIR, O. B.; LI, R. Bridging the reliability gap: INT8 quantization effects on discrimination and calibration in medical imaging. *In*: CONFERENCE ON HEALTH, INFERENCE, AND LEARNING, 2026. **Proceedings of Machine Learning Research**, *[s. l.]*, v. 333, p. 952-965, 2026. Disponível em: <https://proceedings.mlr.press/v333/ozdemir26a.html>. Acesso em: 30 nov. 2026.

RABBI, K. K.; FARABE, M. Z. A. Z.; RAHMAN, M. S. Same predictions, different reasons: the effect of quantization on model explanations. **arXiv**, 2026. DOI: [10.48550/arXiv.2607.22872](https://doi.org/10.48550/arXiv.2607.22872).

SANDLER, M. *et al.* MobileNetV2: inverted residuals and linear bottlenecks. *In*: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2018, Salt Lake City. **Proceedings** [...]. Piscataway: IEEE, 2018. p. 4510-4520. DOI: [10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).

SELVARAJU, R. R. *et al.* Grad-CAM: visual explanations from deep networks via gradient-based localization. *In*: IEEE INTERNATIONAL CONFERENCE ON COMPUTER VISION, 2017, Venice. **Proceedings** [...]. Piscataway: IEEE, 2017. p. 618-626. DOI: [10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).

WORLD HEALTH ORGANIZATION. **Global tuberculosis report 2024**. Geneva: WHO, 2024. Disponível em: <https://www.who.int/publications/i/item/9789240101531>. Acesso em: 6 dez. 2026.

WORLD HEALTH ORGANIZATION. **WHO consolidated guidelines on tuberculosis**: module 2: screening: systematic screening for tuberculosis disease. Geneva: WHO, 2021. Disponível em: <https://www.who.int/publications/i/item/9789240022676>. Acesso em: 6 dez. 2026.
