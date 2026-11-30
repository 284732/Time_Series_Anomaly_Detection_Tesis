"""
Confronto descrittivo dello split di F9 (passo 5, D-46; ``src/tuning/split_compare.py``).

    python scripts/f9_split_compare.py --out reports_local/f9_split_compare

Legge in sola lettura le analisi dei due esperimenti ``configs/experiments/tuning/split_60_20_20.yaml`` e
``split_70_15_15.yaml`` (piano ``configs/analysis/tuning.yaml``), quelle degli slot selezionati (registrate in
``configs/tuning/selected.yaml``), i ``meta.json`` dei fit e il registro; per il controllo delle posizioni legge le
lunghezze di train e test e le label del test delle macchine dev (nessuna metrica calcolata qui). Prima i controlli
(errore se uno fallisce: nessun confronto), poi la lettura descrittiva fissata nel piano del passo 5.
Uscite in una cartella nuova (mai sovrascritta): ``checks.json``, ``positions.csv``, ``per_machine.csv``,
``summary.csv``, ``dl_vs_pca.csv``, ``dl_vs_pca_machines.csv``, ``trained_vs_untrained.csv``,
``trained_vs_untrained_machines.csv``, ``fits_diagnostics.csv``, ``report.md``.
Prima di qualunque lettura di dati, label, store o tabelle rifiuta le config degli split con macchine non dev (D-08).
Codici di uscita: 0 confronto fatto; 1 controlli falliti o tabelle incoerenti; 2 config o argomenti non validi,
macchine non dev, uscita già esistente, albero git modificato.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tuning import grid as tg  # noqa: E402
from src.tuning import split_compare as sc  # noqa: E402
from src.tuning import split_variant as sv  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402


def _analysis_ids(items):
    out = {}
    for it in items or []:
        label, _, aid = it.partition("=")
        if not label or not aid or label in out:
            raise ValueError(f"--analysis-id atteso come SPLIT=ID, una volta per split: {it!r}")
        out[label] = aid
    return out


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o).__name__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", required=True, help="cartella nuova per il report")
    ap.add_argument("--selected", default=str(sv.DEFAULT_SELECTED))
    ap.add_argument("--grid", default=str(tg.DEFAULT_GRID))
    ap.add_argument("--base", default=str(tg.DEFAULT_BASE))
    ap.add_argument("--dev", default=str(tg.DEFAULT_DEV))
    ap.add_argument("--plan", default=str(sv.DEFAULT_PLAN))
    ap.add_argument("--tuning-dir", default=str(tg.DEFAULT_OUT))
    ap.add_argument("--datasets-dir", default=str(ROOT / "configs" / "datasets"))
    ap.add_argument("--analysis-id", action="append", metavar="SPLIT=ID",
                    help=f"analisi da usare per lo split {list(sc.LABELS)} (default: l'unica completa con il piano)")
    ap.add_argument("--repo-root", default=str(ROOT), help="radice del repository per lo stato git")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"errore: la cartella di uscita {out} esiste già (mai sovrascritta)", file=sys.stderr)
        return 2
    git = git_state(args.repo_root)
    if not git.get("ok") or git.get("dirty") is not False:
        print(f"errore: stato git non valido o albero modificato in {args.repo_root}: {git.get('changed_files')}",
              file=sys.stderr)
        return 2
    try:                                 # D-08: prima di leggere dati, label, store o tabelle
        non_dev = sc.non_dev_machines(args.tuning_dir, tg.load_dev_machines(args.dev), args.base)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    if non_dev:
        print("errore: " + "; ".join(non_dev), file=sys.stderr)
        return 2
    try:
        ids = _analysis_ids(args.analysis_id)
        selected = sv.load_selected(args.selected, args.grid, args.base, args.plan)
        plan, splits, slots = sc.load_inputs(selected, args.plan, selected_path=args.selected, grid_path=args.grid,
                                             base_path=args.base, dev_path=args.dev, tuning_dir=args.tuning_dir,
                                             datasets_dir=args.datasets_dir, analysis_ids=ids)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    except sc.CompareInputError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1

    a, b = sc.LABELS
    failures = sc.check_payloads(splits[a], splits[b])
    ident_fail, n_ident = sc.check_selection_identity(splits[a], slots, selected)
    failures += ident_fail
    positions, measures, facts, pos_fail = sc.recompute_positions({lab: d.cfg for lab, d in splits.items()},
                                                                  args.datasets_dir)
    failures += pos_fail
    for d in splits.values():
        failures += sc.check_table_positions(d, measures)
        failures += sc.check_meta_positions(d, facts)
    if failures:
        print("errore: controlli preliminari falliti, nessun confronto:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    try:
        mv = {lab: sc.machine_values(d, selected) for lab, d in splits.items()}
        pm = sc.per_machine(mv)
        summ = sc.summary(pm)
        dl_m, dl_s = sc.dl_vs_pca(pm)
        tvu_m, tvu_s = sc.trained_vs_untrained(splits, selected)
        diag = sc.fits_diagnostics(splits)
    except sc.CompareError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1

    provenance = {"commit": git.get("commit"), "analyses_commit": splits[a].git.get("commit"),
                  "selected_sha256": selected.sha256,
                  **{f"analysis_{lab}": f"{d.experiment} {d.analysis_id} (config_sha256 {d.config_sha256})"
                     for lab, d in splits.items()},
                  "slots": {s: f"{d.experiment} {d.analysis_id}" for s, d in sorted(slots.items())}}
    checks = {"fit_payload uguali salvo split": "ok",
              "righe free del 60/20/20 identiche agli slot selezionati": f"ok ({n_ident} righe)",
              "posizioni (test, maschere, eventi, contesto) uguali tra gli split": f"ok ({len(facts)} macchine)",
              "conteggi e prevalenza delle righe free = ricalcolati": "ok",
              "segmenti e residui del test nei meta.json = ricalcolati": "ok"}
    out.mkdir(parents=True)
    with open(out / "checks.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"provenance": provenance, "checks": checks, "declarations": sc.declarations()}, fh, indent=2,
                  ensure_ascii=False, sort_keys=True, default=_json_default)
        fh.write("\n")
    for name, df in (("positions", positions), ("per_machine", pm), ("summary", summ), ("dl_vs_pca", dl_s),
                     ("dl_vs_pca_machines", dl_m), ("trained_vs_untrained", tvu_s),
                     ("trained_vs_untrained_machines", tvu_m), ("fits_diagnostics", diag)):
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    (out / "report.md").write_text(sc.report_markdown(checks, summ, dl_s, tvu_s, diag, provenance), encoding="utf-8")
    print(f"controlli superati; report in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
