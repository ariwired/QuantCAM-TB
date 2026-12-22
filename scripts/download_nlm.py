"""Baixa os conjuntos Shenzhen e Montgomery do servidor público da NLM.

Uso:
    python download_nlm.py D:/dados

Estrutura gerada:
    <raiz>/shenzhen/CXR_png/, Annotations/, Annotations-2/, ClinicalReadings/,
                    NLM-ChinaCXRSet-ReadMe.docx, shenzhen_consensus_roi.csv
    <raiz>/montgomery/CXR_png/, ManualMask/, ClinicalReadings/,
                      NLM-MontgomeryCXRSet-ReadMe.pdf, montgomery_consensus_roi.csv

Arquivos já baixados são pulados; se a conexão cair, basta rodar de novo.
"""
import argparse
import re
import time
import pathlib
import urllib.request
import urllib.parse

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"

ALVOS = {
    "shenzhen": [
        "Shenzhen-Hospital-CXR-Set/CXR_png/",
        "Shenzhen-Hospital-CXR-Set/Annotations/",
        "Shenzhen-Hospital-CXR-Set/Annotations-2/",
        "Shenzhen-Hospital-CXR-Set/ClinicalReadings/",
        "Shenzhen-Hospital-CXR-Set/NLM-ChinaCXRSet-ReadMe.docx",
        "Shenzhen-Hospital-CXR-Set/shenzhen_consensus_roi.csv",
    ],
    "montgomery": [
        "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/",
        "Montgomery-County-CXR-Set/MontgomerySet/ManualMask/",
        "Montgomery-County-CXR-Set/MontgomerySet/ClinicalReadings/",
        "Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf",
        "Montgomery-County-CXR-Set/MontgomerySet/montgomery_consensus_roi.csv",
    ],
}


def abrir(url, tentativas=3):
    """Conteúdo de `url`, com até `tentativas` tentativas e espera crescente entre elas."""
    for t in range(tentativas):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:
            if t == tentativas - 1:
                raise RuntimeError(f"falha ao baixar {url}: {e}") from e
            time.sleep(5 * (t + 1))


def listar(pasta_url):
    """Arquivos e subpastas listados no `index.html` de uma pasta do servidor.

    O servidor da NLM usa aspas simples ou duplas no `href`, conforme a pasta; as duas são aceitas.
    """
    html = abrir(pasta_url + "index.html").decode("utf-8", "ignore")
    arquivos, pastas = set(), set()
    for href in re.findall(r"""href=['"]([^'"]+)['"]""", html):
        url = urllib.parse.urljoin(pasta_url + "index.html", href)
        if not url.startswith(pasta_url):
            continue
        if url.endswith("/index.html"):
            url = url[: -len("index.html")]
        if url.endswith("/"):
            if url != pasta_url:
                pastas.add(url)
        elif not url.endswith("index.html"):
            arquivos.add(url)
    return sorted(arquivos), sorted(pastas)


def baixar(url, destino):
    """Baixa `url` para `destino`, pulando o que já existe; grava em `.part` e renomeia no fim."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 0:
        return "pulado"
    tmp = destino.with_name(destino.name + ".part")
    tmp.write_bytes(abrir(url))
    tmp.replace(destino)
    return "ok"


def baixar_pasta(pasta_url, destino):
    """Baixa uma pasta do servidor e as subpastas dela."""
    arquivos, pastas = listar(pasta_url)
    if not arquivos and not pastas:
        print(f"AVISO: nada listado em {pasta_url} (confira o formato do index.html)")
    for i, url in enumerate(arquivos, 1):
        nome = urllib.parse.unquote(url[len(pasta_url):])
        print(f"[{i}/{len(arquivos)}] {destino.name}/{nome}: {baixar(url, destino / nome)}")
    for sub in pastas:
        nome_sub = urllib.parse.unquote(sub[len(pasta_url):]).strip("/")
        baixar_pasta(sub, destino / nome_sub)


def main():
    """Baixa as duas bases e confere o número de imagens de cada uma."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raiz", nargs="?", default="dados", help="Pasta de destino (padrão: dados)")
    raiz = pathlib.Path(p.parse_args().raiz)
    for base, itens in ALVOS.items():
        for item in itens:
            url = BASE + item
            if item.endswith("/"):
                nome_pasta = item.rstrip("/").split("/")[-1]
                baixar_pasta(url, raiz / base / nome_pasta)
            else:
                nome = item.split("/")[-1]
                print(f"{base}/{nome}: {baixar(url, raiz / base / nome)}")

    for base, esperado in (("shenzhen", 662), ("montgomery", 138)):
        pngs = list((raiz / base / "CXR_png").glob("*.png"))
        status = "ok" if len(pngs) == esperado else "DIVERGENTE"
        print(f"{base}: {len(pngs)} imagens em CXR_png (esperado {esperado}) -> {status}")


if __name__ == "__main__":
    main()
