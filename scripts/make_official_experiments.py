"""
Genera le config degli esperimenti ufficiali di F10 (passo 7): ``configs/experiments/official/official.yaml`` e
``official_tau0.yaml``, da ``configs/tuning/selected.yaml`` (verificato contro griglia e piano di tuning),
``configs/base.yaml`` e ``configs/dev_machines.yaml`` (``src/tuning/official.py``).

    python scripts/make_official_experiments.py            # scrive i file che mancano o differiscono
    python scripts/make_official_experiments.py --check    # nessuna scrittura; codice 1 se un file manca o differisce

I file generati si committano. Il confronto ignora la differenza CRLF / LF (lettura in modo testo). La cartella è
dedicata (C1): un altro file ``.yaml`` al suo interno è un errore e allora non si scrive nulla (va tolto a mano).
Nessuna lettura di dati, label o risultati; il registro dei file congelati non si tocca.
Codici di uscita: 0 file uguali (o scritti); 1 ``--check`` con file diversi o mancanti, oppure file in più nella
cartella; 2 ingressi non validi.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tuning import grid as tg  # noqa: E402
from src.tuning import official as off  # noqa: E402
from src.tuning import split_variant as sv  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verifica senza scrivere (codice 1 se diversi)")
    ap.add_argument("--selected", default=str(sv.DEFAULT_SELECTED))
    ap.add_argument("--grid", default=str(tg.DEFAULT_GRID))
    ap.add_argument("--base", default=str(tg.DEFAULT_BASE))
    ap.add_argument("--dev", default=str(tg.DEFAULT_DEV))
    ap.add_argument("--plan", default=str(sv.DEFAULT_PLAN))
    ap.add_argument("--out", default=str(off.DEFAULT_OUT))
    args = ap.parse_args(argv)
    try:
        files = off.generate(args.selected, args.grid, args.base, args.dev, args.plan)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"errore: ingressi non validi: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    extra = sorted(p.name for p in out.glob("*.yaml") if p.name not in files) if out.is_dir() else []
    if extra:
        print(f"errore: file non previsti nella cartella degli esperimenti ufficiali {out}: {extra}", file=sys.stderr)
        return 1
    differ = [n for n, text in files.items()
              if not (out / n).is_file() or (out / n).read_text(encoding="utf-8") != text]
    if args.check:
        for n in differ:
            print(f"diverso o mancante: {out / n}")
        print("ok: file generati uguali a selected.yaml" if not differ else f"{len(differ)} file da rigenerare")
        return 1 if differ else 0
    for n in differ:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / n, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(files[n])
        print(f"scritto: {out / n}")
    print(f"{len(files)} file, {len(differ)} scritti, {len(files) - len(differ)} invariati")
    return 0


if __name__ == "__main__":
    sys.exit(main())
