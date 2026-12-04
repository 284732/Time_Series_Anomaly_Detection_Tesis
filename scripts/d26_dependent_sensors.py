"""
D-26: sensori la cui uscita dello scaler canonico dipende dagli estremi del test (macchine di sviluppo).

    python scripts/d26_dependent_sensors.py --out reports_local/d26_dependent

Sola lettura. Spec del dataset e file dev/eval tramite ``build_manifest`` (D-58); si leggono solo ``train/`` e
``test/`` delle macchine con ruolo ``dev`` (D-08, D-51), dopo averne verificato il ruolo, con l'hash dei due file
confrontato con il riferimento D-61 prima e dopo la lettura. **Non apre mai** i file di label (``test_label/``,
``interpretation_label/``): per questo non usa ``Manifest.load`` né ``Manifest.entry``, che leggono anche la label.
Nessun training.

Confini da ``src/data/segments.py::segment_bounds`` con lo split di ``configs/base.yaml`` (``split3`` canonico,
D-05); τ = ``preprocessing.min_range`` di ``configs/base.yaml`` (D-40) e τ = 0 (livello ``official_tau0``).
Per ogni macchina e sensore: ampiezza (max − min, in float32 come ``SMDScaler``) su fit, es, cal e test, e categorie:
  * ``small_fit``: ampiezza su fit in (0; τ), cioè denominatore τ (confronto con float32(τ), come lo scaler);
  * ``zero_fit_varying``: ampiezza nulla su fit e non nulla in almeno uno tra es, cal e test;
  * ``constant_all``: ampiezza nulla su tutti e quattro i segmenti;
  * ``dependent`` = ``small_fit`` oppure ``zero_fit_varying`` (con τ = 0 resta solo il secondo).
Il confronto con il conteggio da ``reports_local/d40/per_sensor.csv`` (15, 8, 36 con τ = 0,02) è in ``summary.json``.

Uscite in una cartella nuova (mai sovrascritta): ``per_sensor.csv``, ``per_machine.csv``, ``summary.json``,
``report.md``. Codici di uscita: 0 fatto; 2 cartella esistente o ruolo/hash non validi.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import build_manifest, expected_relpaths, load_dataset_spec, load_reference_hashes  # noqa: E402
from src.data.segments import Segments, segment_bounds  # noqa: E402
from src.utils.config import load_yaml_strict  # noqa: E402
from src.utils.provenance import file_sha256, git_state  # noqa: E402
from src.utils.schema import SplitConfig  # noqa: E402

DEFAULT_SPEC = ROOT / "configs" / "datasets" / "smd.yaml"
BASE_CONFIG = ROOT / "configs" / "base.yaml"
SEGMENTS = ("fit", "es", "cal", "test")
D40_REFERENCE = {"n_small_fit": 15, "n_zero_fit_varying": 8, "n_constant_all": 36}   # da per_sensor.csv (τ = 0,02)
COUNTS = ("n_small_fit", "n_zero_fit_varying", "n_constant_all", "n_dependent")


# ---------------------------------------------------------------- funzioni pure
def _width32(x: np.ndarray) -> np.ndarray:
    """Ampiezza per sensore come la calcola ``SMDScaler`` (max − min nel tipo dei dati, float32)."""
    x = np.asarray(x, dtype=np.float32)
    return x.max(axis=0) - x.min(axis=0)


def classify_sensors(train: np.ndarray, test: np.ndarray, segs: Segments, tau: float) -> pd.DataFrame:
    """Una riga per sensore: ampiezze su fit, es, cal e test e categorie rispetto a τ (vedi docstring del modulo)."""
    parts = {"fit": train[segs.fit.slice], "es": train[segs.es.slice], "cal": train[segs.cal.slice],
             "test": test[segs.test.slice]}
    w = {k: _width32(v) for k, v in parts.items()}
    tau32 = np.float32(tau)
    small = (w["fit"] > 0) & (w["fit"] < tau32)
    outside = (w["es"] > 0) | (w["cal"] > 0) | (w["test"] > 0)
    zero_var = (w["fit"] == 0) & outside
    const = (w["fit"] == 0) & ~outside
    df = pd.DataFrame({"sensor": np.arange(train.shape[1])})
    for k in SEGMENTS:
        df[f"range_{k}"] = w[k].astype(np.float64)
    df["small_fit"], df["zero_fit_varying"], df["constant_all"] = small, zero_var, const
    df["dependent"] = small | zero_var
    return df


def per_machine(df: pd.DataFrame) -> pd.DataFrame:
    """Conteggi per macchina e τ (colonne ``machine``, ``tau`` richieste)."""
    g = df.groupby(["machine", "tau"], sort=False)
    out = pd.DataFrame({"n_sensors": g.size(), "n_small_fit": g["small_fit"].sum(),
                        "n_zero_fit_varying": g["zero_fit_varying"].sum(), "n_constant_all": g["constant_all"].sum(),
                        "n_dependent": g["dependent"].sum()}).reset_index()
    return out.astype({c: int for c in ("n_sensors",) + COUNTS})


def _base():
    b = load_yaml_strict(BASE_CONFIG)
    split = SplitConfig(b["split"]["mode"], None, tuple(b["split"]["fractions"]))
    return split, float(b["preprocessing"]["min_range"]), int(b["windows"]["window_size"]), b["data"]["data_dir"]


def _read(path: Path) -> np.ndarray:
    # stesso formato e tipo di src/data/loader.py, senza leggere la label
    return pd.read_csv(path, header=None, dtype=np.float32).values


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--data-dir", default=None, help="default: data.data_dir di configs/base.yaml")
    ap.add_argument("--out", required=True, help="cartella nuova")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"[ERRORE] la cartella di uscita esiste già: {out}", file=sys.stderr)
        return 2
    split, tau, window, data_dir_cfg = _base()
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / data_dir_cfg
    spec = load_dataset_spec(args.spec)
    man = build_manifest(spec, data_dir)              # inventario: elenca i nomi, non apre i file
    reference = load_reference_hashes(spec.hashes_file, spec.name) if spec.hashes_file else None

    machines = list(man.machines("dev"))
    frames, bounds, hashes = [], {}, {}
    for m in machines:
        if man.role_of(m) != "dev":                   # ruolo verificato prima di ogni lettura (D-08)
            print(f"[ERRORE] {m}: ruolo {man.role_of(m)!r}, attese solo macchine dev", file=sys.stderr)
            return 2
        rel = expected_relpaths(spec, m)
        paths = {k: man.root / rel[k] for k in ("train", "test")}
        before = {k: file_sha256(p) for k, p in paths.items()}
        if reference is not None:
            bad = [rel[k] for k in paths if reference.get(rel[k]) != before[k]]
            if bad:
                print(f"[ERRORE] hash diverso dal riferimento D-61: {bad}", file=sys.stderr)
                return 2
        train, test = _read(paths["train"]), _read(paths["test"])
        if {k: file_sha256(p) for k, p in paths.items()} != before:
            print(f"[ERRORE] {m}: file cambiato durante la lettura", file=sys.stderr)
            return 2
        if train.shape[1] != spec.n_features or test.shape[1] != spec.n_features:
            print(f"[ERRORE] {m}: numero di sensori diverso da {spec.n_features}", file=sys.stderr)
            return 2
        segs = segment_bounds(len(train), len(test), split, window)
        bounds[m] = {k: [getattr(segs, k).start, getattr(segs, k).stop] for k in SEGMENTS}
        hashes[m] = {rel[k]: before[k] for k in paths}
        for t in (tau, 0.0):
            frames.append(classify_sensors(train, test, segs, t).assign(machine=m, tau=t))

    df = pd.concat(frames, ignore_index=True)
    df = df[["machine", "tau"] + [c for c in df.columns if c not in ("machine", "tau")]]
    pm = per_machine(df)
    totals = {str(t): {c: int(pm.loc[pm.tau == t, c].sum()) for c in ("n_sensors",) + COUNTS} for t in (tau, 0.0)}
    canon = totals[str(tau)]
    git = git_state(ROOT)
    summary = {
        "machines": machines, "tau": tau, "tau_float32": float(np.float32(tau)), "split": split.fit_payload(),
        "window_size": window, "bounds": bounds, "totals": totals,
        "d40_reference": D40_REFERENCE,
        "d40_reference_equal": {k: canon[k] == v for k, v in D40_REFERENCE.items()},
        "labels_read": False, "hashes_checked_against_reference": reference is not None, "file_sha256": hashes,
        "provenance": {"commit": git.get("commit"), "dirty": git.get("dirty"),
                       "script": "scripts/d26_dependent_sensors.py"},
    }

    out.mkdir(parents=True)
    df.to_csv(out / "per_sensor.csv", index=False)
    pm.to_csv(out / "per_machine.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| macchina | τ | (0; τ) su fit | nulla su fit, varia in es/cal/test | costanti su tutti | dipendenti |",
             "|---|---|---|---|---|---|"]
    for r in pm.itertuples(index=False):
        lines.append(f"| {r.machine} | {r.tau:g} | {r.n_small_fit} | {r.n_zero_fit_varying} | {r.n_constant_all} | "
                     f"{r.n_dependent} |")
    for t, v in totals.items():
        lines.append(f"| **totale** | {float(t):g} | {v['n_small_fit']} | {v['n_zero_fit_varying']} | "
                     f"{v['n_constant_all']} | {v['n_dependent']} su {v['n_sensors']} |")
    md = "\n".join(lines) + "\n"
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    print("confronto con per_sensor.csv (15, 8, 36):", summary["d40_reference_equal"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
