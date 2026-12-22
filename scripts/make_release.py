"""Gera o zip do código para a máquina de execução, sem Git, documentos de contexto, dados ou saídas.

Uso:

    python scripts/make_release.py

Grava `dist/codigo_quantcam-tb_<impressão digital>.zip` com o código, os testes, as configurações (sem
`configs/paths.yaml`), o README com a figura, o guia de execução e o `PREREGISTRO.md`.
"""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam.config import ROOT
from quantcam.guard import code_files, code_fingerprint

EXTRA = ("README.md", "LICENSE", "pyproject.toml", "run_smoke.ps1", ".gitignore", "PREREGISTRO.md",
         "docs/guia_de_execucao.md", "docs/figuras/arquitetura.png")


def release_files() -> list[Path]:
    """Código, testes e arquivos de apoio que vão no zip."""
    files = set(code_files(ROOT))
    files.update(p for p in (ROOT / "tests").glob("*.py") if p.is_file())
    files.update(ROOT / name for name in EXTRA if (ROOT / name).exists())
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def main():
    """Grava o zip e mostra o que foi incluído."""
    fingerprint = code_fingerprint(ROOT)
    out = ROOT / "dist" / f"codigo_quantcam-tb_{fingerprint[:12]}.zip"
    out.parent.mkdir(exist_ok=True)
    files = release_files()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"quantcam-tb/{f.relative_to(ROOT).as_posix()}")
    print(f"Zip: {out} ({len(files)} arquivos, {out.stat().st_size / 2**10:.0f} KB)")
    print(f"Impressão digital do código: {fingerprint}")


if __name__ == "__main__":
    main()
