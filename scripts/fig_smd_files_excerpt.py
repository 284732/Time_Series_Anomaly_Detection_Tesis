"""
Estratto dei file di SMD per il capitolo 3: righe del train e delle label di una macchina di sviluppo, come tabelle
LaTeX pronte per ``\\input``.

    python scripts/fig_smd_files_excerpt.py --machine machine-1-7 --out reports_local/fig_smd_estratto

Sola lettura. Spec e file dev/eval tramite ``build_manifest`` (D-58); prima di aprire qualunque file di label si
verifica che la macchina abbia ruolo ``dev`` (D-08, D-51), altrimenti codice 2. Poi ``Manifest.load`` (hash e
controlli della sola macchina, D-59); solo dopo i due file si rileggono come testo, controllando che i byte letti
abbiano lo stesso hash verificato dal manifest. Non apre mai ``interpretation_label/`` né file di altre macchine.

Contenuto di ``smd_estratto.tex`` (due ``tabular`` affiancati, solo ``booktabs`` e ``\\texttt``):
  * train: righe 1–4 del file, primi 5 campi copiati come testo (nessuna riconversione dei float), poi ``\\dots``;
  * label: le 5 righe centrate sulla prima riga con valore 1 (k−2 … k+2, ritagliate ai bordi del file).

Uscite in una cartella nuova (mai sovrascritta): ``smd_estratto.tex``, ``info.json``.
Codici di uscita: 0 fatto; 2 argomenti non validi, cartella esistente o macchina non di sviluppo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fig_smd_example import DEFAULT_MACHINE, DEFAULT_SPEC, _it_int, default_data_dir  # noqa: E402
from src.data.manifest import build_manifest, expected_relpaths, load_dataset_spec  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402

N_TRAIN_ROWS = 4
N_FIELDS_SHOWN = 5
LABEL_HALF = 2              # righe prima e dopo k
SEPARATORS = (",", "\t", ";", " ")


# ---------------------------------------------------------------- funzioni pure
def detect_separator(line: str) -> str:
    """Primo separatore di ``SEPARATORS`` presente nella riga."""
    for sep in SEPARATORS:
        if sep in line:
            return sep
    raise ValueError(f"nessun separatore tra {SEPARATORS!r} nella riga {line[:60]!r}")


def text_lines(raw: bytes) -> List[str]:
    """Righe del file come testo, senza terminatore (``\\n`` o ``\\r\\n``); nessuna riga vuota finale."""
    return raw.decode("ascii").splitlines()


def first_one(label_lines: List[str]) -> int:
    """Numero di riga (base 1) della prima label uguale a 1, letta come testo."""
    for i, s in enumerate(label_lines):
        if s.strip() == "1":
            return i + 1
    raise ValueError("nessuna riga con valore 1")


def label_window(n_lines: int, k: int, half: int = LABEL_HALF) -> Tuple[int, int]:
    """Righe (base 1, estremi inclusi) da k−half a k+half, ritagliate a [1, n_lines]."""
    return max(1, k - half), min(n_lines, k + half)


def render_tex(train_rows: List[Tuple[int, List[str]]], label_rows: List[Tuple[int, str]], source: str) -> str:
    """Due ``tabular`` affiancati: righe del train (campi come testo) e righe delle label."""
    n = len(train_rows[0][1])
    head = " & ".join(["riga"] + [str(i + 1) for i in range(n)] + [r"\dots"])
    out = [f"% generato da scripts/fig_smd_files_excerpt.py ({source}); non modificare a mano",
           r"% richiede \usepackage{booktabs}",
           r"\begin{tabular}{r" + "l" * n + "l}", r"\toprule", head + r" \\", r"\midrule"]
    for r, fields in train_rows:
        out.append(" & ".join([_it_int(r)] + [rf"\texttt{{{f}}}" for f in fields] + [r"\dots"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\qquad",
            r"\begin{tabular}{rl}", r"\toprule", r"riga & valore \\", r"\midrule"]
    for r, v in label_rows:
        out.append(f"{_it_int(r)} & \\texttt{{{v}}}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


# ---------------------------------------------------------------- main
def _read_verified(man, machine: str, kind: str) -> bytes:
    """Byte del file ``kind`` della macchina, con lo stesso hash verificato dal manifest (stessa normalizzazione
    CRLF → LF di ``file_sha256``)."""
    rec = man.entry(machine).files[kind]
    raw = (man.root / rec.relpath).read_bytes()
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != rec.sha256:
        raise RuntimeError(f"{rec.relpath}: hash diverso da quello verificato dal manifest")
    return raw


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--data-dir", default=None, help="default: data.data_dir di configs/base.yaml")
    ap.add_argument("--machine", default=DEFAULT_MACHINE)
    ap.add_argument("--out", required=True, help="cartella nuova")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"[ERRORE] la cartella di uscita esiste già: {out}", file=sys.stderr)
        return 2
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    spec = load_dataset_spec(args.spec)
    man = build_manifest(spec, data_dir)          # inventario: elenca i nomi, non apre i file

    # ruolo prima di qualunque lettura di dati o label (D-08, D-51)
    try:
        role = man.role_of(args.machine)
    except KeyError as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return 2
    if role != "dev":
        print(f"[ERRORE] {args.machine} ha ruolo {role!r}: ammesse solo macchine di sviluppo", file=sys.stderr)
        return 2

    train, test, labels = man.load(args.machine)  # hash e controlli di contenuto (D-59)
    train_lines = text_lines(_read_verified(man, args.machine, "train"))
    label_lines = text_lines(_read_verified(man, args.machine, "test_label"))

    sep = detect_separator(train_lines[0])
    counts = sorted({len(s.split(sep)) for s in train_lines})
    if counts != [spec.n_features]:
        raise RuntimeError(f"campi per riga del train {counts}, attesi {spec.n_features}")
    if len(train_lines) != len(train) or len(label_lines) != len(labels):
        raise RuntimeError("righe di testo diverse dalle righe caricate dal manifest")
    train_rows = [(i + 1, train_lines[i].split(sep)[:N_FIELDS_SHOWN]) for i in range(N_TRAIN_ROWS)]

    k = first_one(label_lines)
    if int(labels[k - 1]) != 1 or labels[:k - 1].any():
        raise RuntimeError("prima label 1 nel testo diversa da quella delle label caricate")
    a, b = label_window(len(label_lines), k)
    label_rows = [(r, label_lines[r - 1].strip()) for r in range(a, b + 1)]

    rel = expected_relpaths(spec, args.machine)
    tex = render_tex(train_rows, label_rows, f"{rel['train']}, {rel['test_label']}")
    git = git_state(ROOT)
    info = {
        "machine": args.machine, "role": role, "output": "smd_estratto.tex",
        "train_file": rel["train"], "label_file": rel["test_label"],
        "separator": sep, "n_fields_per_line": counts[0], "n_features_expected": spec.n_features,
        "n_train_lines": len(train_lines), "n_label_lines": len(label_lines),
        "train_rows_shown": [r for r, _ in train_rows], "n_fields_shown": N_FIELDS_SHOWN,
        "train_fields_shown": {str(r): f for r, f in train_rows},
        "k_first_label_1": k, "label_rows_shown": [a, b],
        "label_values_shown": {str(r): v for r, v in label_rows},
        "data_version": man.data_version(args.machine), "labels_version": man.labels_version(args.machine),
        "git": {"commit": git.get("commit"), "dirty": git.get("dirty")},
        "script": "scripts/fig_smd_files_excerpt.py",
    }
    out.mkdir(parents=True)
    (out / "smd_estratto.tex").write_text(tex, encoding="utf-8", newline="\n")
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: info[key] for key in ("separator", "n_fields_per_line", "k_first_label_1",
                                                 "label_rows_shown")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
