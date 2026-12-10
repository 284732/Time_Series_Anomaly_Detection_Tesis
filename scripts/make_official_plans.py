"""
Genera i piani ufficiali di F10 (passo 8c): ``configs/analysis/official.yaml`` (piano di analisi) e
``configs/stats/official.yaml`` (piano statistico), da ``configs/tuning/selected.yaml``,
``configs/analysis/tuning.yaml``, ``configs/tuning/grid.yaml``, dalle config ufficiali e da costanti con ID di decisione
(``src/tuning/official_plans.py``).

    python scripts/make_official_plans.py            # scrive i file che mancano o differiscono
    python scripts/make_official_plans.py --check    # nessuna scrittura; codice 1 se un file manca o differisce

I file generati si committano. Il confronto ignora la differenza CRLF / LF (lettura in modo testo). Sola lettura di
file di configurazione (mai dataset/, store*/, results/); il registro dei file congelati non si tocca.
Codici di uscita: 0 file uguali (o scritti); 1 ``--check`` con file diversi o mancanti; 2 ingressi non validi.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tuning import official_plans as op  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verifica senza scrivere (codice 1 se diversi)")
    ap.add_argument("--root", default=str(op._ROOT), help="radice con la cartella configs/ (predefinita: repository)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        files = op.generate(root)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"errore: ingressi non validi: {exc}", file=sys.stderr)
        return 2
    differ = [rel for rel, text in files.items()
              if not (root / rel).is_file() or (root / rel).read_text(encoding="utf-8") != text]
    if args.check:
        for rel in differ:
            print(f"diverso o mancante: {root / rel}")
        print("ok: piani generati uguali alle fonti" if not differ else f"{len(differ)} file da rigenerare")
        return 1 if differ else 0
    for rel in differ:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        with open(root / rel, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(files[rel])
        print(f"scritto: {root / rel}")
    print(f"{len(files)} file, {len(differ)} scritti, {len(files) - len(differ)} invariati")
    return 0


if __name__ == "__main__":
    sys.exit(main())
