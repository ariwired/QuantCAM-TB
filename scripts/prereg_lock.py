"""Gera a trava do pré-registro (`PREREGISTRO.lock.json`) na máquina de quem mantém o código.

Uso, depois da rodada 1 e de preencher o `PREREGISTRO.md` com os hashes recebidos:

    python scripts/prereg_lock.py --hashes <pasta do pacote prep>/manifests/prereg_hashes.json

Envie à máquina de execução o `PREREGISTRO.md` e o `PREREGISTRO.lock.json`. O código lá precisa ser
idêntico ao desta máquina; se o código mudar depois, gere um novo zip e uma nova trava.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam.config import ROOT
from quantcam.guard import LOCK_NAME, create_lock


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hashes", required=True, help="prereg_hashes.json vindo do pacote da rodada 1")
    args = p.parse_args()
    hashes = json.loads(Path(args.hashes).read_text(encoding="utf-8"))
    lock = create_lock(hashes)
    print(f"{LOCK_NAME} gravado em {ROOT}")
    print(f"Impressão digital do código: {lock['code_fingerprint']}")
    print(f"Arquivos de dados travados: {', '.join(lock['data_sha256'])}")
    print("Envie PREREGISTRO.md e PREREGISTRO.lock.json para a máquina de execução.")


if __name__ == "__main__":
    main()
