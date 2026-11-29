# QuantCAM-TB

Estabilidade do Grad-CAM entre CNNs FP32 e INT8 na triagem de tuberculose em raio-X de tórax.

O passo a passo completo para a máquina que roda os experimentos (`como treinar.md`) é enviado à parte; abaixo, o resumo.

Este guia é para quem roda os experimentos. Não edite código nem configurações; o único arquivo a editar é
`configs/paths.yaml`. Rode as três rodadas na ordem e pare entre elas até receber a mensagem combinada.
O projeto não usa Git na máquina de execução: o código chega como zip.

## Antes de começar

- Windows com GPU NVIDIA e driver atualizado (a RTX 5060 exige driver com suporte a CUDA 12.8 ou superior).
- 30 GB livres em disco (zips, dados descompactados, cache e saídas).
- Python 3.12 instalado.
- Desative a suspensão automática do Windows nas noites de execução.

## Instalação

Descompacte o zip recebido (`quantcam-tb_<código>.zip`) em `D:\` e, no PowerShell:

```powershell
cd D:\quantcam-tb
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy configs\paths.example.yaml configs\paths.yaml
```

Edite `configs/paths.yaml` com as pastas dos dados e do cache.

## Dados

- **TBX11K**: [página do projeto](https://mmcheng.net/tb/) ou [Academic Torrents](https://academictorrents.com/details/07a9e9d43be209b1547f4829c9cb376f30551d6c) (3,31 GB). Descompacte sem renomear pastas. O código usa só as listas oficiais e ignora `imgs/extra` e `imgs/test`; não apague nada.
- **Shenzhen** e **Montgomery**: `python scripts/download_nlm.py D:/dados` baixa as duas bases do [servidor da NLM](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html) para `D:/dados/shenzhen` e `D:/dados/montgomery`. Leia o ReadMe de cada base e envie os termos de uso.
- Não abra nem inspecione Shenzhen e Montgomery além do necessário para descompactar.
- Os pesos do ImageNet são baixados na primeira execução; a máquina precisa de internet na rodada 1.

## Rodada 1: preparação (cerca de 10 a 40 min)

```powershell
python scripts/00_env_check.py --config configs/minimo.yaml
python scripts/01_manifests.py --config configs/minimo.yaml
python scripts/02_cache.py --config configs/minimo.yaml
python scripts/03_dedup.py --config configs/minimo.yaml
python scripts/04_train.py --config configs/minimo.yaml --pilot
python scripts/99_bundle.py --stage prep
```

O piloto treina a ResNet-50 por 3 épocas e mostra as imagens por segundo; anote a linha "Piloto: ...".

**Envie** o `.zip` gerado em `runs/bundles/`. **Pare e espere** um zip novo do código, com nome terminado
em `_com-trava.zip`.

## Rodada 2: treino e análise interna (uma noite)

Apague o código antigo e descompacte o zip `_com-trava` por cima da pasta. Assim nenhum arquivo antigo de
código sobra para divergir da trava. `runs/`, `.venv/` e `configs/paths.yaml` ficam:

```powershell
cd D:\quantcam-tb
Remove-Item -Recurse -Force src, scripts
Get-ChildItem configs -Exclude paths.yaml | Remove-Item -Force
Expand-Archive -Force D:\<zip _com-trava> D:\
.\run_minimo.ps1
python scripts/99_bundle.py --stage internal
```

O treino completo só começa se a trava do pré-registro conferir: mesmo código, mesmo `PREREGISTRO.md` e
mesmos sorteios da rodada 1. `run_minimo.ps1` roda os estágios 04 a 10 e o 12 em sequência. Pode ser
interrompido (Ctrl+C ou queda de energia) e retomado com o mesmo comando: cada etapa pula o que já terminou e
o treino continua do último checkpoint. Se terminar com `CHECK`, não é erro seu: só avise.

**Envie** o `.zip` interno. Suba também as pastas `runs/fp32/*/best.pt` para uma pasta compartilhada.
**Pare e espere** a mensagem "pode rodar o externo".

## Rodada 3: teste externo (cerca de 1 h)

```powershell
python scripts/11_external.py --config configs/minimo.yaml
python scripts/12_stats.py --config configs/minimo.yaml
python scripts/99_bundle.py --stage final
```

**Envie** o `.zip` final. Não rode `11_external.py` uma segunda vez.

## Se der erro

- Não apague nada em `runs/` e não mude código.
- Envie: o comando, as últimas 50 linhas do terminal, o arquivo `runs/logs/<estágio>.log` e `runs/env_check.json`.
- "no kernel image is available": reinstale o torch com o índice `cu128` (comando da instalação).
- "Trava do pré-registro não confere": a mensagem lista o que divergiu (código, `PREREGISTRO.md` ou sorteios); envie-a.
- Falta de memória na GPU durante o treino: avise; a correção (lote menor) chega como um zip novo do código
  com uma trava nova. Para atualizar, descompacte o zip novo por cima da pasta, sem apagar `runs/`, `.venv/`
  nem `configs/paths.yaml`. Nas etapas de avaliação o lote diminui sozinho.

## O que o pacote inclui

| Inclui | Exclui |
| --- | --- |
| `config.yaml`, `env.json`, `log.txt`, `metrics.json`, `history.csv` de cada execução | Checkpoints `*.pt` e modelos `*.onnx` |
| Manifestos, tabelas, mapas (`*.npz`), relatório | Cache de imagens (`*.npy`) |
| Grades de conferência e folhas de duplicatas | Imagens originais |
| Impressão digital do código e lista de marcadores `DONE`, `CHECK` e `EXTERNAL_DONE` | `configs/paths.yaml` |

## Para quem mantém o código

```powershell
pytest
.\run_smoke.ps1
python scripts/make_release.py
python scripts/prereg_lock.py --bundle <caminho>/quantcam_minimo_prep_<data>.zip
python scripts/make_release.py
```

- `make_release.py` gera `dist/quantcam-tb_<impressão digital>.zip` só com o código, os testes e as
  configurações (sem `configs/paths.yaml`, documentos de contexto, dados ou saídas).
- `prereg_lock.py` lê o pacote da rodada 1, preenche no `PREREGISTRO.md` os hashes dos sorteios e o número de
  exclusões por duplicata e grava `PREREGISTRO.lock.json`. Revise o `PREREGISTRO.md` antes: depois da trava
  ele não muda. Rode `make_release.py` de novo para gerar o zip `_com-trava` e envie só esse zip. O
  `make_release.py` recusa empacotar uma trava desatualizada. Se o código mudar depois da trava, gere uma trava
  nova e um zip novo, e declare a mudança como desvio.
- O ensaio (`configs/smoke.yaml`) usa um subconjunto do TBX11K, MobileNetV2 com duas sementes e duas épocas, e
  um "externo" falso tirado do desenvolvimento, sem tocar Shenzhen e Montgomery. As saídas vão para `runs_smoke/`.
