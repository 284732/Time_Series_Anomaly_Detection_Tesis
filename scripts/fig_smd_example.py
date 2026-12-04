"""
Figura illustrativa di SMD per il capitolo 3 (``fig:smd-esempio``): una macchina di sviluppo, train seguito da test.

    python scripts/fig_smd_example.py --out reports_local/fig_smd_esempio

Sola lettura. Spec del dataset e file dev/eval tramite ``build_manifest`` (D-58); prima di aprire qualunque file di
label si verifica che la macchina abbia ruolo ``dev`` (D-08, D-51), altrimenti codice 2. Poi ``Manifest.load``
(hash e controlli della sola macchina scelta, D-59). Non apre mai ``interpretation_label/`` né file di altre macchine.

Regole fissate prima di vedere il grafico:
  * sensori: i primi 4 in ordine di indice di colonna non costanti sull'intera serie (train + test), cioè con
    massimo diverso dal minimo; nessuna eccezione (``select_sensors``);
  * eventi: tratti massimali di istanti con etichetta 1 (``label_events``), stessa definizione di ``n_events`` dello
    stadio di analisi; nella regione valutata dello scenario primario (test senza i primi e gli ultimi W−1 istanti,
    D-20, D-22) si contano sulle label ritagliate, come nella pipeline.

Uscite in una cartella nuova (mai sovrascritta): ``smd_esempio.pdf`` (vettoriale), ``smd_esempio.png`` (200 dpi),
``info.json``. Codici di uscita: 0 fatto; 2 argomenti non validi, cartella esistente o macchina non di sviluppo.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import build_manifest, load_dataset_spec  # noqa: E402
from src.utils.config import load_yaml_strict  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402

DEFAULT_SPEC = ROOT / "configs" / "datasets" / "smd.yaml"
BASE_CONFIG = ROOT / "configs" / "base.yaml"
DEFAULT_MACHINE = "machine-1-7"
N_SENSORS = 4
CM = 1 / 2.54
FIG_W_CM, FIG_H_CM = 15.0, 11.0
FONT_PT = 9
PNG_DPI = 200
LINE_COLOR = "#1a1a1a"       # dati: linea scura
EVENT_COLOR = "#d62728"      # fasce: chiare per trasparenza, grigio chiaro in bianco e nero
EVENT_ALPHA = 0.22


# ---------------------------------------------------------------- funzioni pure
def select_sensors(x: np.ndarray, k: int = N_SENSORS) -> List[int]:
    """Primi ``k`` indici di colonna (base 0) non costanti su ``x`` (serie intera, righe = istanti)."""
    x = np.asarray(x)
    non_const = [j for j in range(x.shape[1]) if x[:, j].max() != x[:, j].min()]
    if len(non_const) < k:
        raise ValueError(f"solo {len(non_const)} sensori non costanti, ne servono {k}")
    return non_const[:k]


def label_events(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Tratti massimali di 1 come (inizio, fine esclusa)."""
    b = np.asarray(labels).astype(np.int8).ravel()
    d = np.diff(np.concatenate(([0], b, [0])))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def window_size_from_base() -> int:
    """W = ``windows.window_size`` di ``configs/base.yaml`` (protocollo canonico)."""
    return int(load_yaml_strict(BASE_CONFIG)["windows"]["window_size"])


def default_data_dir() -> Path:
    """``data.data_dir`` di ``configs/base.yaml``, relativo alla radice del repository."""
    return ROOT / load_yaml_strict(BASE_CONFIG)["data"]["data_dir"]


# ---------------------------------------------------------------- figura
def _it_int(v, _pos=None) -> str:
    return f"{int(round(v)):,}".replace(",", ".")


def _it_dec(v, _pos=None) -> str:
    return f"{v:g}".replace(".", ",")


def make_figure(series: np.ndarray, n_train: int, sensors: List[int], events: List[Tuple[int, int]]):
    """4 pannelli impilati, asse orizzontale condiviso (indice dell'istante sulla serie train + test)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    rc = {"font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
          "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "ps.fonttype": 42}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(len(sensors), 1, sharex=True, figsize=(FIG_W_CM * CM, FIG_H_CM * CM))
        t = np.arange(len(series))
        for ax, j in zip(axes, sensors):
            for s, e in events:
                ax.axvspan(n_train + s - 0.5, n_train + e - 0.5, color=EVENT_COLOR, alpha=EVENT_ALPHA, lw=0)
            ax.plot(t, series[:, j], color=LINE_COLOR, lw=0.45, clip_on=False)
            ax.axvline(n_train - 0.5, color="black", ls=(0, (4, 2)), lw=0.9)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(FuncFormatter(_it_dec))
            ax.set_ylabel(f"sensore {j + 1}")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[-1].set_xlim(0, len(series) - 1)
        axes[-1].xaxis.set_major_formatter(FuncFormatter(_it_int))
        axes[-1].set_xlabel("istante (indice)")
        handles = [Line2D([], [], color="black", ls=(0, (4, 2)), lw=0.9, label="fine del train"),
                   Patch(facecolor=EVENT_COLOR, alpha=EVENT_ALPHA, lw=0, label="evento")]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.align_ylabels(axes)
        fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6)
    return fig


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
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

    train, test, labels = man.load(args.machine)
    W = window_size_from_base()
    series = np.vstack([train, test])
    sensors = select_sensors(series)
    events = label_events(labels)
    lo, hi = W - 1, len(test) - (W - 1)
    y_eval = labels[lo:hi]
    git = git_state(ROOT)

    info = {
        "machine": args.machine, "role": role, "figure": "fig:smd-esempio",
        "sensor_rule": f"primi {N_SENSORS} indici di colonna con max != min su train + test",
        "sensors_0based": sensors, "sensors_1based": [j + 1 for j in sensors],
        "constant_sensors_skipped_0based": [j for j in range(sensors[-1]) if j not in sensors],
        "sensor_ranges": {str(j + 1): float(series[:, j].max() - series[:, j].min()) for j in sensors},
        "n_train": int(len(train)), "n_test": int(len(test)),
        "n_events_test": len(events), "prevalence_test": float(labels.sum() / len(labels)),
        "window_size": W, "eval_region": [lo, hi], "n_eval_points": int(hi - lo),
        "n_events_eval_region": len(label_events(y_eval)),
        "prevalence_eval_region": float(y_eval.sum() / len(y_eval)),
        "events_test": [list(ev) for ev in events],
        "data_version": man.data_version(args.machine), "labels_version": man.labels_version(args.machine),
        "git": {"commit": git.get("commit"), "dirty": git.get("dirty")},
        "script": "scripts/fig_smd_example.py",
    }

    fig = make_figure(series, len(train), sensors, events)
    out.mkdir(parents=True)
    fig.savefig(out / "smd_esempio.pdf")
    fig.savefig(out / "smd_esempio.png", dpi=PNG_DPI)
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("sensors_1based", "n_train", "n_test", "n_events_test",
                                            "n_events_eval_region", "n_eval_points", "prevalence_test",
                                            "prevalence_eval_region")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
