"""Gera o zip do código para a máquina de execução, sem Git, documentos de contexto, dados ou saídas.

Uso:

    python scripts/make_release.py

Grava `dist/quantcam-tb_<impressão digital>.zip` com o código, os testes, as configurações (sem
`configs/paths.yaml`), o README e, se existirem, o `PREREGISTRO.md` e o `PREREGISTRO.lock.json`.
"""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam.config import ROOT
from quantcam.guard import LOCK_NAME, PREREG_NAME, code_files, code_fingerprint, lock_status

EXTRA = ("README.md", "pyproject.toml", "run_smoke.ps1", ".gitignore", PREREG_NAME, LOCK_NAME)


def release_files() -> list[Path]:
    """Código, testes e arquivos de apoio que vão no zip."""
    files = set(code_files(ROOT))
    files.update(p for p in (ROOT / "tests").glob("*.py") if p.is_file())
    files.update(ROOT / name for name in EXTRA if (ROOT / name).exists())
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def main():
    """Recusa empacotar uma trava desatualizada; senão grava o zip e mostra o que foi incluído."""
    has_lock = (ROOT / LOCK_NAME).exists()
    if has_lock:
        ok, msg = lock_status(ROOT)
        if not ok:
            raise SystemExit(f"Trava desatualizada ({msg}). Rode de novo scripts/prereg_lock.py antes de empacotar.")
    fingerprint = code_fingerprint(ROOT)
    suffix = "_com-trava" if has_lock else ""
    out = ROOT / "dist" / f"quantcam-tb_{fingerprint[:12]}{suffix}.zip"
    out.parent.mkdir(exist_ok=True)
    files = release_files()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"quantcam-tb/{f.relative_to(ROOT).as_posix()}")
    print(f"Zip: {out} ({len(files)} arquivos, {out.stat().st_size / 2**10:.0f} KB)")
    print(f"Impressão digital do código: {fingerprint}")
    print(f"Trava do pré-registro incluída: {'sim (' + lock_status(ROOT)[1] + ')' if has_lock else 'não'}")


if __name__ == "__main__":
    main()
