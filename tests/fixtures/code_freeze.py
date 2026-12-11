"""
Codice congelato nei repository sintetici dei test ``kind: official`` (F10 passo 9a): copia dei file tracciati di
``src/`` del repository vero (copia di lavoro) e dei file di ``frozen.CODE_FILES``, in un commit proprio, così
l'impronta di ``HEAD`` del repository sintetico esiste e il registro può contenerla. Il codice eseguito dai test resta
quello del repository vero: nel repository sintetico la copia serve solo all'impronta.
"""

import subprocess
from pathlib import Path

from src.utils import frozen
from tests.fixtures.git_repo import git

ROOT = Path(__file__).resolve().parents[2]


def tracked_src_files() -> list:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", frozen.CODE_TREE], capture_output=True,
                         check=True).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def add_code(root: Path, message: str = "codice") -> None:
    """Copia ``src/`` (file tracciati) e ``CODE_FILES`` dal repository vero e committa solo quei file."""
    rels = tracked_src_files() + list(frozen.CODE_FILES)
    for rel in rels:
        if not (ROOT / rel).is_file():          # file tracciato cancellato nella copia di lavoro
            continue
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # testo in LF, come gli oggetti del repository vero (core.autocrlf): stessi id git a parità di contenuto
        dst.write_bytes((ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    git(root, "add", "--", frozen.CODE_TREE, *frozen.CODE_FILES)
    git(root, "commit", "-q", "-m", message)


def code_block(root: Path) -> dict:
    """Blocco ``code`` del registro per ``HEAD`` di ``root``."""
    return frozen.code_fingerprint(root).as_dict()
