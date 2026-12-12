"""
Interprete finto per il test di ``scripts/f11_chain.ps1`` (F10 passo 9a): riceve gli argomenti destinati a
``python -m src.cli``, registra la chiamata in ``FAKE_CALLS`` (una riga JSON) e termina con il codice scelto per il
passo in ``FAKE_CODES`` (mappa JSON passo → codice, predefinito 0). ``FAKE_OUTPUT`` (9c-bis): mappa JSON passo →
file il cui contenuto si scrive byte per byte su stdout (per esempio l'uscita reale di un comando della CLI). Nessuna
CLI vera, nessun dato.
"""

import json
import os
import sys
from pathlib import Path


def step_of(argv):
    """``-m src.cli <stadio> <config> ...`` → ``<stadio>_<nome della config>`` (es. ``fit_official_tau0``)."""
    return f"{argv[2]}_{Path(argv[3]).stem}"


def main(argv):
    step = step_of(argv)
    with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": step, "argv": argv}) + "\n")
    print(f"fake {step}")
    print("avviso su stderr", file=sys.stderr)
    out = json.loads(os.environ.get("FAKE_OUTPUT") or "{}").get(step)
    if out is not None:
        sys.stdout.flush()
        sys.stdout.buffer.write(Path(out).read_bytes())
        sys.stdout.buffer.flush()
    return int(json.loads(os.environ.get("FAKE_CODES") or "{}").get(step, 0))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
