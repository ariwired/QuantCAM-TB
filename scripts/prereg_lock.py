"""Gera a trava do pré-registro (`PREREGISTRO.lock.json`) na máquina de quem mantém o código.

Uso, depois da rodada 1 e da revisão do `PREREGISTRO.md`:

    python scripts/prereg_lock.py --bundle <caminho>/quantcam_minimo_prep_<data>.zip

O script lê `manifests/prereg_hashes.json` e `dedup/summary.json` do pacote da rodada 1, preenche no
`PREREGISTRO.md` os hashes e o número de exclusões por duplicata, e grava a trava. Em seguida, gere o zip do
código (`python scripts/make_release.py`), que já leva o `PREREGISTRO.md` e a trava, e envie só esse zip.
Também aceita `--hashes <prereg_hashes.json>` no lugar do pacote.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam.config import ROOT
from quantcam.guard import LOCK_NAME, PREREG_NAME, create_lock, fill_prereg


def read_bundle(path: Path) -> tuple[dict, str | None]:
    """Hashes dos sorteios e resumo das exclusões a partir do pacote `prep`."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if "manifests/prereg_hashes.json" not in names:
            raise SystemExit(f"{path} não tem manifests/prereg_hashes.json: é o pacote da rodada 1 (--stage prep)?")
        hashes = json.loads(z.read("manifests/prereg_hashes.json"))
        excluded = None
        if "dedup/summary.json" in names:
            s = json.loads(z.read("dedup/summary.json"))
            parts = ", ".join(f"{k.replace('|', ' / ')}: {v}" for k, v in s.get("excluded_by_dataset_split", {}).items())
            excluded = f"{s.get('excluded_total', 0)}" + (f" ({parts})" if parts else "")
    return hashes, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", help="zip da rodada 1 (quantcam_minimo_prep_*.zip)")
    src.add_argument("--hashes", help="prereg_hashes.json avulso")
    args = p.parse_args()
    if args.bundle:
        hashes, excluded = read_bundle(Path(args.bundle))
    else:
        hashes, excluded = json.loads(Path(args.hashes).read_text(encoding="utf-8")), None
    prereg = ROOT / PREREG_NAME
    prereg.write_text(fill_prereg(prereg.read_text(encoding="utf-8"), hashes, excluded), encoding="utf-8")
    lock = create_lock(hashes)
    print(f"{PREREG_NAME} preenchido e {LOCK_NAME} gravado em {ROOT}")
    print(f"Impressão digital do código: {lock['code_fingerprint']}")
    print(f"Arquivos de dados travados: {', '.join(lock['data_sha256'])}")
    if excluded is not None:
        print(f"Exclusões por duplicata: {excluded}")
    print("Próximo passo: python scripts/make_release.py e envie o zip gerado.")


if __name__ == "__main__":
    main()
