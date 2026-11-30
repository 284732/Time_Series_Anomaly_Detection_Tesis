"""
Selezione delle configurazioni di tuning di F9 (passo 4, D-41; ``src/tuning/selection.py``).

    python scripts/f9_select.py --out reports_local/f9_selection
    python scripts/f9_select.py --check            # ricalcola e confronta con configs/tuning/selected.yaml

Legge in sola lettura le K analisi di slot (piano ``configs/analysis/tuning.yaml``), i ``meta.json`` dei fit e il
registro; non legge dati né label. Verifica prima che gli esperimenti siano quelli generati dalla griglia e che tutte
le analisi siano complete, coerenti con config e piano, sullo stesso commit e con albero pulito. Scrive
``configs/tuning/selected.yaml`` (mai sovrascritto: file nuovo, oppure ``--check``) e il report in una cartella nuova.
Codici di uscita: 0 selezione fatta (o ``--check`` identico); 1 ingressi incoerenti, tabelle incoerenti, famiglia senza
candidate, ``--check`` diverso; 2 config o argomenti non validi, uscite già esistenti, albero git modificato.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tuning import grid as tg  # noqa: E402
from src.tuning import selection as sel  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402

DEFAULT_SELECTED = ROOT / "configs" / "tuning" / "selected.yaml"
DEFAULT_PLAN = ROOT / "configs" / "analysis" / "tuning.yaml"


def _analysis_ids(items):
    out = {}
    for it in items or []:
        slot, _, aid = it.partition("=")
        if not slot.isdigit() or not aid or int(slot) in out:
            raise ValueError(f"--analysis-id atteso come SLOT=ID, una volta per slot: {it!r}")
        out[int(slot)] = aid
    return out


def render_selected(doc) -> str:
    head = [
        "# GENERATO da scripts/f9_select.py (F9 passo 4, D-41): non modificare a mano.",
        "# Configurazioni globali per famiglia selezionate sulle 6 macchine dev (esperimento esplorativo). Nessun valore",
        "# di metrica: criterio, valori e dichiarazioni nel report (reports_local/f9_selection/, escluso da git).",
        "# derived: AE non addestrati (D-69), architettura e scoring dell'AE selezionato, non selezionati.",
    ]
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, allow_unicode=True,
                                                   width=120)


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o).__name__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", help="cartella nuova per il report (obbligatoria senza --check)")
    ap.add_argument("--check", action="store_true", help="ricalcola e confronta con --selected, senza scrivere")
    ap.add_argument("--selected", default=str(DEFAULT_SELECTED))
    ap.add_argument("--grid", default=str(tg.DEFAULT_GRID))
    ap.add_argument("--base", default=str(tg.DEFAULT_BASE))
    ap.add_argument("--dev", default=str(tg.DEFAULT_DEV))
    ap.add_argument("--tuning-dir", default=str(tg.DEFAULT_OUT))
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--datasets-dir", default=str(ROOT / "configs" / "datasets"))
    ap.add_argument("--analysis-id", action="append", metavar="SLOT=ID",
                    help="analisi da usare per lo slot (default: l'unica completa con il plan_sha256 del piano)")
    ap.add_argument("--repo-root", default=str(ROOT), help="radice del repository per lo stato git")
    args = ap.parse_args(argv)
    selected_path = Path(args.selected)
    out = Path(args.out) if args.out else None
    if not args.check:
        if out is None:
            print("errore: --out obbligatorio senza --check", file=sys.stderr)
            return 2
        if out.exists():
            print(f"errore: la cartella di uscita {out} esiste già (mai sovrascritta)", file=sys.stderr)
            return 2
        if selected_path.exists():
            print(f"errore: {selected_path} esiste già (mai sovrascritto; --check per verificarlo)", file=sys.stderr)
            return 2
    elif not selected_path.is_file():
        print(f"errore: --check senza {selected_path}", file=sys.stderr)
        return 2
    git = git_state(args.repo_root)
    if not git.get("ok") or git.get("dirty") is not False:
        print(f"errore: stato git non valido o albero modificato in {args.repo_root}: {git.get('changed_files')}",
              file=sys.stderr)
        return 2
    try:
        ids = _analysis_ids(args.analysis_id)
        grid = tg.load_grid(args.grid)
        plan, psha, slots = sel.load_inputs(grid, args.plan, grid_path=args.grid, base_path=args.base,
                                            dev_path=args.dev, tuning_dir=args.tuning_dir,
                                            datasets_dir=args.datasets_dir, analysis_ids=ids)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    except sel.SelectionInputError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    commits = {sd.git.get("commit") for sd in slots.values()}
    if len(commits) != 1:
        print(f"errore: analisi su commit diversi {sorted(map(str, commits))}", file=sys.stderr)
        return 1
    try:
        combos = sel.combo_table(slots, grid, plan)
        chosen = sel.select(combos, grid)
        cap_counts, cap_items = sel.fits_at_cap(slots)
        pca_k, pca_budget = sel.pca_effective_k(slots, grid)
        prov = {"analyses_commit": commits.pop(),
                "grid_sha256": hashlib.sha256(Path(args.grid).read_bytes()).hexdigest(),
                "plan_sha256": psha,
                "analyses": {int(s): {"experiment": sd.experiment, "analysis_id": sd.analysis_id,
                                      "config_sha256": sd.config_sha256} for s, sd in sorted(slots.items())}}
        doc = sel.selected_document(grid, chosen, slots, prov)
    except sel.SelectionError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    text = render_selected(doc)
    if args.check:
        same = selected_path.read_text(encoding="utf-8") == text
        print(f"{selected_path}: {'identico' if same else 'DIVERSO'} dal ricalcolo")
        return 0 if same else 1

    report_prov = {**prov, "commit": git.get("commit")}
    out.mkdir(parents=True)
    combos.to_csv(out / "combos.csv", index=False, lineterminator="\n")
    cap_counts.to_csv(out / "fits_at_cap_counts.csv", index=False, lineterminator="\n")
    cap_items.to_csv(out / "fits_at_cap.csv", index=False, lineterminator="\n")
    pca_k.to_csv(out / "pca_k.csv", index=False, lineterminator="\n")
    summary = {"provenance": report_prov, "selected_at_cap": sel.selected_at_cap(chosen, cap_counts, cap_items),
               "pca_budget": pca_budget, "declarations": sel.declarations(grid, pca_budget),
               "families": {f: {"best": c["best"], "second": c["second"], "decided_by": c["decided_by"],
                                "n_candidates": c["n_candidates"], "n_combos": c["n_combos"]}
                            for f, c in chosen.items()}}
    with open(out / "selection.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, sort_keys=True, default=_json_default)
        fh.write("\n")
    (out / "report.md").write_text(sel.report_markdown(grid, slots, combos, chosen, cap_counts, cap_items, pca_k,
                                                       pca_budget, report_prov), encoding="utf-8")
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    with open(selected_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    for f, c in chosen.items():
        b = c["best"]
        print(f"{f}: slot {b['slot']} {b['window_time_agg']}/{b['sensor_agg']}/{b['normalizer']} "
              f"(deciso da: {c['decided_by']})")
    print(f"scritto: {selected_path}; report in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
