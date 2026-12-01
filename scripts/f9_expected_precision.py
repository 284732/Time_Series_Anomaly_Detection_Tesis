"""
Precisione attesa degli IC di RQ2 (F9 passo 7, piano approvato il 2026-12-01; ``src/planning/precision.py``).

    python scripts/f9_expected_precision.py --out reports_local/f9_expected_precision

Simula la semilarghezza attesa dell'IC bootstrap-t stratificato di D-76 (``src/stats/bootstrap.py`` senza modifiche)
sul disegno 6/7/9 delle macchine di valutazione (numerosità dalla config, nessun loro dato) e legge la deviazione
standard dei Δ(DL − pca) delle 6 macchine dev dalle analisi dei due split del passo 5, con le funzioni e i controlli
di ``src/tuning/split_compare.py`` (D-08: config con macchine non dev rifiutate prima di qualunque lettura).
Uscite in una cartella nuova (mai sovrascritta): ``precision.csv``, ``replicates.csv.gz``, ``kappa.json``,
``dev_sd.csv``, ``report.md``. Nessuna probabilità degli esiti di RQ2.
Codici di uscita: 0 fatto; 1 controlli falliti o tabelle incoerenti; 2 config o argomenti non validi, macchine non
dev, uscita già esistente, albero git modificato.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning import precision as pr  # noqa: E402
from src.tuning import grid as tg  # noqa: E402
from src.tuning import split_compare as sc  # noqa: E402
from src.tuning import split_variant as sv  # noqa: E402
from src.utils.provenance import environment, git_state  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402

DATASET_SPEC = "smd.yaml"


def dataset_groups(datasets_dir) -> dict:
    """Gruppi del dataset dalla spec (solo config)."""
    spec = yaml.safe_load((Path(datasets_dir) / DATASET_SPEC).read_text(encoding="utf-8"))
    return {str(g): list(ms) for g, ms in spec["groups"].items()}


def load_dev_deltas(args):
    """Δ(DL − pca) per macchina dev nei due split (``split_compare.dl_vs_pca``), dopo i controlli del passo 5 che non
    leggono dati: ingressi (controllo 1), ``fit_payload`` uguali salvo lo split, righe identiche agli slot.
    Restituisce (tabella, provenienza, errori dei controlli)."""
    selected = sv.load_selected(args.selected, args.grid, args.base, args.plan)
    _, splits, slots = sc.load_inputs(selected, args.plan, selected_path=args.selected, grid_path=args.grid,
                                      base_path=args.base, dev_path=args.dev, tuning_dir=args.tuning_dir,
                                      datasets_dir=args.datasets_dir)
    a, b = sc.LABELS
    failures = sc.check_payloads(splits[a], splits[b])
    failures += sc.check_selection_identity(splits[a], slots, selected)[0]
    if failures:
        return None, None, failures
    mv = {lab: sc.machine_values(d, selected) for lab, d in splits.items()}
    dl_m, _ = sc.dl_vs_pca(sc.per_machine(mv))
    prov = {**{f"analysis_{lab}": f"{d.experiment} {d.analysis_id}" for lab, d in splits.items()},
            "selected_sha256": selected.sha256}
    return dl_m, prov, []


def _fmt(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def bad_replicates_section(summ, kap) -> list:
    """Se ci sono repliche degenerate o in errore: E[h] e σ* anche senza le degenerate, accanto alla versione
    principale (h = 0); altrimenti lo dice esplicitamente."""
    n_deg, n_err, n_rep = int(summ["n_degenerate"].sum()), int(summ["n_error"].sum()), int(summ["n_rep"].sum())
    if n_deg + n_err == 0:
        return [f"Nessuna replica degenerate né in errore (0 su {n_rep}, in tutte le forme e i σ): la versione "
                "principale e quella senza le degenerate coincidono."]
    lines = [f"Repliche degenerate {n_deg} e in errore {n_err} su {n_rep}. Le repliche in errore non hanno IC e "
             "sono escluse in entrambe le versioni; le degenerate sono nella principale con h = 0.", "",
             "| forma | σ | n degenerate | n error | E[h] principale | E[h] senza degenerate |", "|---|---|---|---|---|---|"]
    for _, r in summ[(summ["n_degenerate"] > 0) | (summ["n_error"] > 0)].iterrows():
        lines.append(f"| {r['shape']} | {_fmt(r['sigma'], 3)} | {int(r['n_degenerate'])} | {int(r['n_error'])} | "
                     f"{_fmt(r.get('mean_h'))} | {_fmt(r.get('mean_h_excl_degenerate'))} |")
    lines += ["", "| forma | σ* principale | σ* senza degenerate |", "|---|---|---|"]
    for shape, k in kap.items():
        if k["n_degenerate"] or k["n_error"]:
            lines.append(f"| {shape} | {_fmt(k['sigma_star_mean'])} | {_fmt(k['sigma_star_mean_excl_degenerate'])} |")
    return lines


def report_markdown(summ, kap, dev_sd, info, prov) -> str:
    d = info["design"]
    lines = ["# F9 passo 7: precisione attesa degli IC di RQ2 (descrittiva)", "",
             f"Bootstrap-t stratificato (D-76), strati {d['group_sizes']}, livello 1 − {d['alpha']}/{d['m']} = "
             f"{d['level']:.5f}, B = {d['n_boot']}, R = {d['r_main']} per forma (griglia: {d['r_grid']}); "
             f"seed dati {d['seed_data']}, indici {d['seed_indices']}; δ = {d['delta']}.", "",
             "## Provenienza", ""] + [f"- {k}: {v}" for k, v in prov.items()] + [
             "", "## κ = E[h]/σ e σ* = δ/κ per forma", "",
             "| forma | κ (media) | κ (mediana) | σ* (media) | σ* (mediana) | errore MC di κ |", "|---|---|---|---|---|---|"]
    for shape, k in kap.items():
        lines.append(f"| {shape} | {_fmt(k['kappa_mean'])} | {_fmt(k['kappa_median'])} | {_fmt(k['sigma_star_mean'])} "
                     f"| {_fmt(k['sigma_star_median'])} | {_fmt(k['mc_se_kappa'], 5)} |")
    lines += ["", "## Repliche degenerate o in errore", ""] + bad_replicates_section(summ, kap)
    lin = info["linearity_max_rel_error"]
    lines += ["", f"Linearità (griglia contro σ·h(1), stesse repliche): scarto relativo massimo {lin!r}.", "",
              "## Semilarghezza attesa per forma e σ", "",
              "| forma | σ | E[h] | sd(h) | q05 | q50 | q95 | E[h]/δ | n bootstrap_t | n degenerate | n error |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        lines.append(f"| {r['shape']} | {_fmt(r['sigma'], 3)} | {_fmt(r.get('mean_h'))} | {_fmt(r.get('sd_h'))} | "
                     f"{_fmt(r.get('q05_h'))} | {_fmt(r.get('q50_h'))} | {_fmt(r.get('q95_h'))} | "
                     f"{_fmt(r.get('mean_h_over_delta'), 3)} | {int(r['n_bootstrap_t'])} | {int(r['n_degenerate'])} | "
                     f"{int(r['n_error'])} |")
    lines += ["", "## σ dei Δ(DL − pca) sulle 6 macchine dev (ap_norm)", "",
              "| coppia | split | sd totale [IC 95%] | sd dentro i gruppi [IC 95%] |", "|---|---|---|---|"]
    for _, r in dev_sd.iterrows():
        lines.append(f"| {r['pair']} | {r['split']} | {_fmt(r['sd_total'])} [{_fmt(r['sd_total_ci_lower'])}, "
                     f"{_fmt(r['sd_total_ci_upper'])}] | {_fmt(r['sd_within'])} [{_fmt(r['sd_within_ci_lower'])}, "
                     f"{_fmt(r['sd_within_ci_upper'])}] |")
    lines += ["", "## Dichiarazioni", ""] + [f"- {x}" for x in pr.declarations(d["delta"])]
    return "\n".join(lines) + "\n"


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
    ap.add_argument("--repo-root", default=str(ROOT), help="radice del repository per lo stato git")
    ap.add_argument("--r-main", type=int, default=pr.R_MAIN, help=argparse.SUPPRESS)     # solo per i test
    ap.add_argument("--r-grid", type=int, default=pr.R_GRID, help=argparse.SUPPRESS)
    ap.add_argument("--n-boot", type=int, default=pr.N_BOOT, help=argparse.SUPPRESS)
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
        dev = tg.load_dev_machines(args.dev)
        non_dev = sc.non_dev_machines(args.tuning_dir, dev, args.base)
        groups_all = dataset_groups(args.datasets_dir)
        sizes = pr.eval_group_sizes(groups_all, dev)
    except (ConfigError, ValueError, OSError, KeyError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    if non_dev:
        print("errore: " + "; ".join(non_dev), file=sys.stderr)
        return 2
    dev_groups = {m: g for g, ms in groups_all.items() for m in ms if m in set(dev)}
    try:
        dl_m, prov, failures = load_dev_deltas(args)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    except (sc.CompareInputError, sc.CompareError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    if failures:
        print("errore: controlli preliminari falliti:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    try:
        dev_sd = pr.dev_sd_table(dl_m, dev_groups)
        reps, summ, info = pr.run(sizes, r_main=args.r_main, r_grid=args.r_grid, n_boot=args.n_boot)
    except ValueError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1

    env = environment()
    prov = {"commit": git.get("commit"), **prov,
            "torch_num_threads": env["torch_num_threads"], "python": env["python"],
            "numpy": env["packages"].get("numpy"), "lock_sha256": env["lock_sha256"]}
    out.mkdir(parents=True)
    summ.to_csv(out / "precision.csv", index=False, lineterminator="\n")
    reps.to_csv(out / "replicates.csv.gz", index=False, lineterminator="\n")
    dev_sd.to_csv(out / "dev_sd.csv", index=False, lineterminator="\n")
    with open(out / "kappa.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"provenance": prov, **info, "declarations": pr.declarations(info["design"]["delta"])}, fh,
                  indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    (out / "report.md").write_text(report_markdown(summ, info["kappa"], dev_sd, info, prov), encoding="utf-8")
    n_bad = int(summ["n_error"].sum() + summ["n_degenerate"].sum())
    print(f"fatto; report in {out}" + (f" (repliche degenerate o in errore: {n_bad}, riportate)" if n_bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
