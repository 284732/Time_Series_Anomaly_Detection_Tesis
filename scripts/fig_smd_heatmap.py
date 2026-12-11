"""
Mappa di calore dei sensori di una macchina di sviluppo di SMD per il capitolo 3: train seguito da test, solo valori.

    python scripts/fig_smd_heatmap.py --machine machine-1-7 --out reports_local/fig_smd_mappa

Sola lettura. Spec e file dev/eval tramite ``build_manifest`` (D-58); prima di aprire qualunque file di label si
verifica che la macchina abbia ruolo ``dev`` (D-08, D-51), altrimenti codice 2. Poi ``Manifest.load`` (hash e
controlli della sola macchina, D-59). Non apre mai ``interpretation_label/`` né file di altre macchine. Le label
sono caricate solo per i controlli del manifest: la figura non mostra nessuna etichetta.

Figura: righe = sensori 1…n dall'alto, colonne = istanti del train seguiti dal test, colore = valore (scala
sequenziale fissa 0–1), linea tratteggiata al confine train/test. ``imshow`` con ``aspect="auto"``,
``interpolation="nearest"`` e ``rasterized=True`` (300 dpi nel PDF, per contenerne la dimensione).

Uscite in una cartella nuova (mai sovrascritta): ``smd_mappa.pdf``, ``smd_mappa.png`` (200 dpi), ``info.json``.
Codici di uscita: 0 fatto; 2 argomenti non validi, cartella esistente o macchina non di sviluppo.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fig_smd_example import DEFAULT_MACHINE, DEFAULT_SPEC, _it_dec, _it_int, default_data_dir  # noqa: E402
from src.data.manifest import build_manifest, load_dataset_spec  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402

FIG_W_IN, FIG_H_IN = 5.4, 3.4
FONT_PT = 9
PNG_DPI = 200
PDF_RASTER_DPI = 300
CMAP = "viridis"            # sequenziale, percettivamente uniforme, leggibile in scala di grigi
PDF_METADATA = {"Creator": None, "Producer": None, "CreationDate": None}
RC = {"font.family": "serif", "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
      "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "ps.fonttype": 42}
IMAGE_GID = "sensor_heatmap"


# ---------------------------------------------------------------- funzioni pure
def constant_sensors(x: np.ndarray) -> List[int]:
    """Indici di colonna (base 0) con massimo uguale al minimo su ``x`` (righe = istanti)."""
    x = np.asarray(x)
    return [j for j in range(x.shape[1]) if x[:, j].max() == x[:, j].min()]


# ---------------------------------------------------------------- figura
def make_figure(series: np.ndarray, n_train: int):
    """Mappa di calore sensori × istanti (sensore 1 in alto), confine train/test tratteggiato."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.ticker import FuncFormatter

    n_t, n_s = series.shape
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
        im = ax.imshow(series.T, aspect="auto", interpolation="nearest", cmap=CMAP, vmin=0.0, vmax=1.0,
                       origin="upper", extent=(-0.5, n_t - 0.5, n_s + 0.5, 0.5), rasterized=True)
        im.set_gid(IMAGE_GID)
        ax.axvline(n_train - 0.5, color="white", ls=(0, (4, 2)), lw=0.9,     # bordo nero: visibile su ogni colore
                   path_effects=[patheffects.withStroke(linewidth=1.8, foreground="black")])
        ax.set_yticks(sorted({1, *range(5, n_s + 1, 5), n_s}))
        ax.xaxis.set_major_formatter(FuncFormatter(_it_int))
        ax.set_xlabel("indice dell'istante")
        ax.set_ylabel("sensore")
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
        cb.ax.yaxis.set_major_formatter(FuncFormatter(_it_dec))
        cb.set_label("valore")
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main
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

    train, test, _labels = man.load(args.machine)  # label solo per i controlli del manifest, mai mostrate
    series = np.vstack([train, test])
    const_all = constant_sensors(series)
    const_train = constant_sensors(train)
    git = git_state(ROOT)
    info = {
        "machine": args.machine, "role": role, "figure": "mappa di calore dei sensori (solo valori)",
        "n_sensors": int(series.shape[1]), "n_train": int(len(train)), "n_test": int(len(test)),
        "train_test_boundary_x": len(train) - 0.5,
        "constant_sensors_whole_series_0based": const_all,
        "constant_sensors_whole_series_1based": [j + 1 for j in const_all],
        "n_constant_sensors_whole_series": len(const_all),
        "constant_sensors_train_0based": const_train,
        "constant_sensors_train_1based": [j + 1 for j in const_train],
        "n_constant_sensors_train": len(const_train),
        "constant_on_train_only_1based": [j + 1 for j in const_train if j not in const_all],
        "value_min": float(series.min()), "value_max": float(series.max()),
        "colormap": CMAP, "color_range": [0.0, 1.0], "labels_shown": False,
        "pdf_raster_dpi": PDF_RASTER_DPI, "png_dpi": PNG_DPI,
        "data_version": man.data_version(args.machine), "labels_version": man.labels_version(args.machine),
        "git": {"commit": git.get("commit"), "dirty": git.get("dirty")},
        "script": "scripts/fig_smd_heatmap.py",
    }

    fig = make_figure(series, len(train))
    out.mkdir(parents=True)
    fig.savefig(out / "smd_mappa.pdf", dpi=PDF_RASTER_DPI, metadata=PDF_METADATA)
    fig.savefig(out / "smd_mappa.png", dpi=PNG_DPI)
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("n_train", "n_test", "constant_sensors_whole_series_1based",
                                            "constant_sensors_train_1based")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
