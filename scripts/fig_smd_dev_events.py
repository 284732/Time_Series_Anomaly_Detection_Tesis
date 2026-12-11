"""
Eventi anomali nel test delle 6 macchine di sviluppo di SMD per il capitolo 3: una riga per macchina.

    python scripts/fig_smd_dev_events.py --out reports_local/fig_smd_eventi

Sola lettura. Spec e file dev/eval tramite ``build_manifest`` (D-58); prima di aprire qualunque file di label si
verifica che le macchine richieste (``DEV_ORDER``) siano esattamente le macchine ``dev`` del file dev/eval (D-08,
D-51), altrimenti codice 2. Poi ``Manifest.load`` di una macchina alla volta (hash e controlli, D-59). Non apre mai
``interpretation_label/`` né file di macchine di valutazione.

Figura: asse x = indice dell'istante nel test, ogni riga lunga quanto il proprio test; eventi (tratti massimali di
label 1, ``label_events``) come fasce piene, con un bordo sottile perché anche gli eventi di un istante restino
visibili; regioni escluse dalla valutazione nello scenario primario (primi e ultimi W−1 istanti, D-20, D-22)
ombreggiate in grigio chiaro. A destra: numero di eventi e prevalenza nella regione valutata (label ritagliate).

Verifica bloccante prima di scrivere: istanti valutati, eventi e prevalenza (in %, due decimali) uguali a
``docs/f8_protocol_switch.md`` §7 (``F8_SECTION7``). Se non coincidono lo script si ferma, stampa le differenze e
non scrive nulla.

Uscite in una cartella nuova (mai sovrascritta): ``smd_eventi.pdf``, ``smd_eventi.png`` (200 dpi), ``info.json``.
Codici di uscita: 0 fatto; 2 argomenti non validi, cartella esistente o macchine diverse dalle dev; 3 verifica con
§7 fallita.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fig_smd_example import (DEFAULT_SPEC, _it_int, default_data_dir, label_events,  # noqa: E402
                                     window_size_from_base)
from src.data.manifest import build_manifest, load_dataset_spec  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402

DEV_ORDER = ("machine-1-1", "machine-1-7", "machine-2-6", "machine-2-8", "machine-3-8", "machine-3-11")
# docs/f8_protocol_switch.md §7: (n_eval_points, n_events, prevalenza in % a due decimali)
F8_SECTION7: Dict[str, Tuple[int, int, str]] = {
    "machine-1-1": (28281, 8, "9.53"),
    "machine-1-7": (23499, 13, "10.20"),
    "machine-2-6": (28545, 8, "1.49"),
    "machine-2-8": (23505, 1, "0.68"),
    "machine-3-8": (28506, 6, "4.81"),
    "machine-3-11": (28498, 3, "0.69"),
}
FIG_W_IN = 5.4
ROW_H_IN = 0.42
FONT_PT = 9
PNG_DPI = 200
EVENT_COLOR = "#b2182b"
EVENT_EDGE_PT = 0.4         # bordo della fascia: larghezza minima visibile per gli eventi di pochi istanti
EXCLUDED_COLOR = "#d9d9d9"
FRAME_COLOR = "#4d4d4d"
PDF_METADATA = {"Creator": None, "Producer": None, "CreationDate": None}
RC = {"font.family": "serif", "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
      "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "ps.fonttype": 42}
EVENT_GID = "event"


# ---------------------------------------------------------------- funzioni pure
def eval_stats(labels: np.ndarray, W: int) -> dict:
    """Regione valutata dello scenario primario [W−1, T−W+1) (D-20, D-22): punti, eventi ritagliati, prevalenza."""
    lo, hi = W - 1, len(labels) - (W - 1)
    y = np.asarray(labels)[lo:hi]
    return {"eval_region": [lo, hi], "n_eval_points": int(hi - lo), "n_events": len(label_events(y)),
            "n_anomalous_points": int(y.sum()), "prevalence": float(y.sum() / len(y))}


def pct2(p: float) -> str:
    """Prevalenza in % con due decimali (punto decimale), per il confronto con §7."""
    return f"{100 * p:.2f}"


def check_section7(stats: Dict[str, dict], expected: Dict[str, Tuple[int, int, str]]) -> List[str]:
    """Differenze rispetto a §7 (lista vuota se tutto coincide)."""
    diffs = []
    for m, s in stats.items():
        got = (s["n_eval_points"], s["n_events"], pct2(s["prevalence"]))
        if got != tuple(expected[m]):
            diffs.append(f"{m}: calcolato (punti, eventi, %) = {got}, §7 = {tuple(expected[m])}")
    return diffs


def _it_pct(p: float) -> str:
    return pct2(p).replace(".", ",") + " %"


# ---------------------------------------------------------------- figura
def make_figure(rows: List[Tuple[str, np.ndarray, dict]], W: int):
    """Una riga per macchina: (nome, label del test, statistiche della regione valutata)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import FuncFormatter

    t_max = max(len(y) for _, y, _ in rows)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False,
                                 figsize=(FIG_W_IN, 0.55 + ROW_H_IN * len(rows)))
        axes = axes[:, 0]
        for ax, (name, y, st) in zip(axes, rows):
            T = len(y)
            lo, hi = st["eval_region"]
            ax.axvspan(-0.5, lo - 0.5, color=EXCLUDED_COLOR, lw=0)
            ax.axvspan(hi - 0.5, T - 0.5, color=EXCLUDED_COLOR, lw=0)
            for s, e in label_events(y):
                ax.axvspan(s - 0.5, e - 0.5, facecolor=EVENT_COLOR, edgecolor=EVENT_COLOR, lw=EVENT_EDGE_PT,
                           gid=EVENT_GID)
            ax.add_patch(Rectangle((-0.5, 0), T, 1, fill=False, ec=FRAME_COLOR, lw=0.5))
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_ylabel(name.replace("machine-", ""), rotation=0, ha="right", va="center")
            for side in ("top", "right", "left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", length=0)
            n_ev = st["n_events"]
            ax.text(1.02, 0.5, f"{n_ev} {'evento' if n_ev == 1 else 'eventi'}, {_it_pct(st['prevalence'])}",
                    transform=ax.transAxes, ha="left", va="center")
        axes[-1].spines["bottom"].set_visible(True)
        axes[-1].tick_params(axis="x", length=3)
        axes[-1].set_xlim(-0.5, t_max - 0.5)
        axes[-1].xaxis.set_major_formatter(FuncFormatter(_it_int))
        axes[-1].set_xlabel("indice dell'istante nel test")
        handles = [Patch(facecolor=EVENT_COLOR, lw=0, label="evento"),
                   Patch(facecolor=EXCLUDED_COLOR, lw=0, label=f"esclusi dalla valutazione (W−1 = {W - 1})")]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.42, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()), h_pad=0.3)
    return fig


def n_event_patches(fig) -> int:
    """Fasce di evento disegnate (identificate da ``EVENT_GID``)."""
    return sum(1 for ax in fig.axes for p in ax.patches if p.get_gid() == EVENT_GID)


# ---------------------------------------------------------------- main
def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--data-dir", default=None, help="default: data.data_dir di configs/base.yaml")
    ap.add_argument("--out", required=True, help="cartella nuova")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"[ERRORE] la cartella di uscita esiste già: {out}", file=sys.stderr)
        return 2
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    spec = load_dataset_spec(args.spec)
    man = build_manifest(spec, data_dir)          # inventario: elenca i nomi, non apre i file

    # ruoli prima di qualunque lettura di dati o label (D-08, D-51): esattamente le dev del file dev/eval
    machines = list(DEV_ORDER)
    try:
        roles = {m: man.role_of(m) for m in machines}
        dev = set(man.machines("dev"))
    except (KeyError, ConfigError) as exc:    # macchina sconosciuta o spec senza split_file
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return 2
    not_dev = [m for m, r in roles.items() if r != "dev"]
    if not_dev or len(set(machines)) != len(machines) or set(machines) != dev:
        print(f"[ERRORE] macchine richieste {machines} diverse dalle dev del file dev/eval {sorted(dev)} "
              f"(non dev: {not_dev})", file=sys.stderr)
        return 2
    missing = [m for m in machines if m not in F8_SECTION7]
    if missing:
        print(f"[ERRORE] macchine senza valori di riferimento in §7: {missing}", file=sys.stderr)
        return 2

    W = window_size_from_base()
    rows, stats, versions = [], {}, {}
    for m in machines:
        _train, test, labels = man.load(m)        # hash e controlli della sola macchina (D-59)
        if len(labels) != len(test):
            raise RuntimeError(f"{m}: label e test di lunghezza diversa")
        st = eval_stats(labels, W)
        st.update({"n_test": int(len(labels)), "n_events_test": len(label_events(labels)),
                   "prevalence_test": float(labels.sum() / len(labels))})
        rows.append((m, labels, st))
        stats[m] = st
        versions[m] = {"data_version": man.data_version(m), "labels_version": man.labels_version(m)}

    diffs = check_section7(stats, F8_SECTION7)
    for m, s in stats.items():
        print(f"{m}: punti {s['n_eval_points']}, eventi {s['n_events']}, prevalenza {s['prevalence']:.6f}")
    if diffs:
        print("[ERRORE] verifica con docs/f8_protocol_switch.md §7 fallita; nessuna uscita scritta:",
              file=sys.stderr)
        for d in diffs:
            print("  " + d, file=sys.stderr)
        return 3

    fig = make_figure(rows, W)
    n_drawn = n_event_patches(fig)
    if n_drawn != sum(s["n_events_test"] for s in stats.values()):
        raise RuntimeError(f"fasce disegnate {n_drawn} != eventi del test")
    git = git_state(ROOT)
    info = {
        "figure": "eventi nel test delle macchine di sviluppo", "machines": machines, "window_size": W,
        "excluded_each_side": W - 1, "event_edge_pt": EVENT_EDGE_PT,
        "per_machine": {m: {**stats[m],
                            "prevalence_4dp": round(stats[m]["prevalence"], 4),
                            "prevalence_pct_2dp": pct2(stats[m]["prevalence"]),
                            "events_test": [list(ev) for ev in label_events(rows[i][1])],
                            **versions[m]}
                        for i, m in enumerate(machines)},
        "section7_check": {"source": "docs/f8_protocol_switch.md §7", "passed": True,
                           "expected": {m: list(F8_SECTION7[m]) for m in machines}},
        "n_event_patches": n_drawn,
        "git": {"commit": git.get("commit"), "dirty": git.get("dirty")},
        "script": "scripts/fig_smd_dev_events.py",
    }
    out.mkdir(parents=True)
    fig.savefig(out / "smd_eventi.pdf", metadata=PDF_METADATA)
    fig.savefig(out / "smd_eventi.png", dpi=PNG_DPI)
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
