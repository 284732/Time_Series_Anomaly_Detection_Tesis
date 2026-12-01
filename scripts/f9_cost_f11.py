"""
Costo, disco e calendario di F11 (F9 passo 8, piano approvato il 2026-12-01; ``src/planning/cost.py``).

    python scripts/f9_cost_f11.py --out reports_local/f9_cost_f11

Legge in sola lettura: lunghezze di train e test delle 22 macchine di valutazione e delle 6 dev (conteggio di righe,
nessuna label); tabella ``fits`` e ``meta.json`` dei fit del punto selezionato (analisi 60/20/20 del passo 5) e del
70/15/15 (back-test); ``meta.json`` del pilota (``store_pilot/``); registro (durate dei run del passo 5 e del passo 6);
dimensioni delle cartelle dei fit e delle due analisi del passo 6. Nessuna metrica.
Uscite in una cartella nuova (mai sovrascritta): ``lengths.csv``, ``rates.csv``, ``fits_estimate.csv``,
``analyze.csv``, ``disk.csv``, ``backtest.csv``, ``calendar.csv``, ``report.md``.
Codici di uscita: 0 fatto; 1 ingressi incoerenti; 2 config o argomenti non validi, macchine non dev nelle config
lette, uscita già esistente, albero git modificato.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.fit_plan import plan_tasks  # noqa: E402
from src.pipeline.store import Store  # noqa: E402
from src.planning import cost as co  # noqa: E402
from src.tuning import grid as tg  # noqa: E402
from src.tuning import split_compare as sc  # noqa: E402
from src.tuning import split_variant as sv  # noqa: E402
from src.utils.analysis_plan import load_analysis_plan, plan_sha256  # noqa: E402
from src.utils.config import load_experiment  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402

DATASET_SPEC = "smd.yaml"
TIMING_CFG = ROOT / "configs" / "experiments" / "timing" / "f9_timing_v1.yaml"
PLAN_NO = ROOT / "configs" / "analysis" / "timing_no_rolling.yaml"
PLAN_WITH = ROOT / "configs" / "analysis" / "timing_with_rolling.yaml"
PILOT_STORE = ROOT / "store_pilot"


def dataset_groups(datasets_dir) -> dict:
    spec = yaml.safe_load((Path(datasets_dir) / DATASET_SPEC).read_text(encoding="utf-8"))
    return {str(g): list(ms) for g, ms in spec["groups"].items()}


def completed_analysis(rows, experiment: str, psha: str):
    """(run_id, analysis_id) dell'unica analisi completata dell'esperimento con quel piano (registro)."""
    found = [(r["run_id"], r["note"].split("analysis_id", 1)[1].strip()) for r in rows
             if r["experiment"] == experiment and r["stage"] == "analyze" and r["status"] == "completed"
             and r["plan_sha256"] == psha and "analysis_id" in r["note"]]
    if len(found) != 1:
        raise co.CostError(f"{experiment}: attesa una sola analisi completata con il piano {psha[:12]}…, "
                           f"trovate {len(found)}")
    return found[0]


def completed_fit_run(rows, experiment: str) -> str:
    found = [r["run_id"] for r in rows if r["experiment"] == experiment and r["stage"] == "fit"
             and r["status"] == "completed"]
    if len(found) != 1:
        raise co.CostError(f"{experiment}: atteso un solo run di fit completato, trovati {len(found)}")
    return found[0]


def pilot_keys(pilot_store: Path, selected) -> list:
    """Fit del pilota con modello e parametri selezionati (dal ``fit_payload`` dei ``meta.json``)."""
    want = {f: e["params"] for f, e in selected.selected.items()}
    keys = []
    for p in sorted((pilot_store / "fits").glob("*/meta.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        m = (meta.get("model") or {}).get("name")
        if m in want and meta.get("fit_payload", {}).get("model", {}).get("params") == want[m]:
            keys.append(p.parent.name)
    return keys


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def collect(args):
    """Tutti gli ingressi (nessuna metrica). Restituisce un dizionario di tabelle e valori."""
    store = Store(args.store)
    rows = store.read_registry()
    cfg60 = load_experiment(Path(args.tuning_dir) / "split_60_20_20.yaml")
    W, step, s_ = cfg60.windows.window_size, cfg60.windows.train_step, cfg60.split
    dev = list(tg.load_dev_machines(args.dev))
    groups = dataset_groups(args.datasets_dir)
    eval_m = [m for g in sorted(groups) for m in groups[g] if m not in set(dev)]
    data_dir = Path(args.data_dir)
    lengths_eval = co.machine_lengths(data_dir, eval_m, s_, W, step)
    lengths_dev = co.machine_lengths(data_dir, dev, s_, W, step)

    psha_tuning = plan_sha256(load_analysis_plan(args.plan))
    out = {"lengths_eval": lengths_eval, "lengths_dev": lengths_dev, "max_epochs": cfg60.training.max_epochs}
    prov = {}
    for exp, key in (("f9_split_60_20_20", "sel"), ("f9_split_70_15_15", "bt")):
        rid, aid = completed_analysis(rows, exp, psha_tuning)
        fits = store.read_table(store.root / "runs" / "exploratory" / exp / "analyses" / aid, "fits")
        out[f"rec_{key}"] = co.fit_records(fits["fit_key"], store.read_meta, W, step)
        prov[f"analysis_{exp}"] = aid
        if key == "sel":
            out["sizes"] = {k: co.fit_dir_sizes(store.root / "fits" / k) for k in fits["fit_key"]}
    out["wall_bt"] = co.registry_duration(rows, completed_fit_run(rows, "f9_split_70_15_15"))

    selected = sv.load_selected(args.selected, args.grid, args.base, args.plan)
    pstore = Store(args.pilot_store)
    out["rec_pilot"] = co.fit_records(pilot_keys(Path(args.pilot_store), selected), pstore.read_meta, W, step)

    tcfg = load_experiment(TIMING_CFG)
    tasks = plan_tasks(tcfg, tcfg.data.machines, {m: "dv" for m in tcfg.data.machines})
    fits_per_machine_v1 = len(tasks) // len(tcfg.data.machines)
    dur, size = {}, {}
    for lab, plan in (("without", PLAN_NO), ("with", PLAN_WITH)):
        rid, aid = completed_analysis(rows, tcfg.name, plan_sha256(load_analysis_plan(plan)))
        dur[lab] = co.registry_duration(rows, rid)
        size[lab] = _dir_bytes(store.root / "runs" / "exploratory" / tcfg.name / "analyses" / aid)
        prov[f"timing_{lab}"] = aid
    out.update({"timing_seconds": dur, "timing_bytes": size, "fits_per_machine_v1": fits_per_machine_v1,
                "timing_machines": list(tcfg.data.machines), "provenance": prov})
    return out


def _f(x, nd=2):
    return f"{float(x):.{nd}f}"


def report_markdown(t) -> str:
    L = ["# F9 passo 8: costo, disco e calendario di F11 (stima)", ""]
    L += [f"- {k}: {v}" for k, v in t["provenance"].items()] + [""]
    L += ["## Fit di un esperimento di F11 (ore a muro)", "", "| scenario | ore |", "|---|---|"]
    for s in co.SCENARIOS:
        L.append(f"| {s} | {_f(t['fits'][f'seconds_{s}'].sum() / 3600)} |")
    L += ["", f"Fit: {int(t['fits']['n_fits'].sum())}. Per modello in `fits_estimate.csv`.", "",
          "## analyze per esperimento (ore)", "", "| k coppie mobili | ore |", "|---|---|"]
    for k, h in sorted(t["analyze_hours"].items()):
        L.append(f"| {k} | {_f(h)} |")
    L += ["", f"Controllo: con k = {co.TIMING_PAIRS} la stima vale {_f(t['analyze_hours'][co.TIMING_PAIRS])} h "
          "(passo 6: 1,49 h).", "", "## Disco per esperimento (GB)", "",
          f"Fit: {_f(t['disk']['bytes'].sum() / 1e9)} GB; analisi: " +
          ", ".join(f"k = {k} {_f(b / 1e9, 3)} GB" for k, b in sorted(t["analysis_bytes"].items())), "",
          "## Back-test sul 70/15/15", ""] + [f"- {k}: {_f(v, 3)}" for k, v in t["backtest"].items()]
    cal = t["calendar"]
    view = cal[(cal["k_pairs"] == co.TIMING_PAIRS) & (cal["start"] == co.START_DATES[0])]
    L += ["", f"## Calendario (fit `{co.CALENDAR_SCENARIO}`, k = {co.TIMING_PAIRS}, inizio {co.START_DATES[0]})", "",
          "| esperimenti | margine fit | ore | ore/giorno | giorni | fine | margine al 10/12 | margine al 15/12 |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in view.iterrows():
        L.append(f"| {r['n_experiments']} | {int(r['fit_margin'] * 100)}% | {_f(r['hours'], 1)} | {r['hours_per_day']} | "
                 f"{_f(r['days_needed'])} | {r['end']} | {_f(r['margin_days_2026-12-10'])} | "
                 f"{_f(r['margin_days_2026-12-15'])} |")
    L += ["", "Altre date d'inizio e altri k in `calendar.csv`.", "", "## Ipotesi e fonti di errore", ""]
    L += [f"- {a}" for a in co.assumptions()]
    return "\n".join(L) + "\n"


def compute(inp):
    rt = co.rates(inp["rec_sel"])
    pilot = co.pilot_rates(inp["rec_pilot"])
    fits = co.estimate_fits(rt, inp["lengths_eval"], pilot, inp["max_epochs"])
    fpm_f11 = int(fits["n_fits"].sum()) // len(inp["lengths_eval"])
    coef = co.analyze_coefficients(inp["timing_seconds"]["without"], inp["timing_seconds"]["with"],
                                   co.analysis_units(inp["lengths_dev"].set_index("machine")
                                                     .loc[inp["timing_machines"]].reset_index(),
                                                     inp["fits_per_machine_v1"]))
    units = co.analysis_units(inp["lengths_eval"], fpm_f11)
    an_h = {k: co.analyze_seconds(coef, units, k) / 3600 for k in co.K_PAIRS}
    disk = co.estimate_disk(co.disk_rates(inp["rec_sel"], inp["sizes"]), rt, inp["lengths_eval"])
    ratio = (fpm_f11 * len(inp["lengths_eval"])) / (inp["fits_per_machine_v1"] * len(inp["timing_machines"]))
    an_b = {k: co.analysis_disk_bytes(inp["timing_bytes"]["without"], inp["timing_bytes"]["with"], k, ratio)
            for k in co.K_PAIRS}
    fit_h = fits[f"seconds_{co.CALENDAR_SCENARIO}"].sum() / 3600
    cal = co.calendar(fit_h, an_h)
    bt = co.backtest(rt, inp["rec_bt"], inp["wall_bt"])
    analyze_df = pd.DataFrame([{"k_pairs": k, "hours": h, "static_coef": coef["static"],
                                "per_pair_coef": coef["per_pair"], "units": units, "analysis_bytes": an_b[k]}
                               for k, h in sorted(an_h.items())])
    return {"rates": rt.assign(pilot_rate=rt["model"].map(pilot)), "fits": fits, "analyze_hours": an_h,
            "analyze": analyze_df, "disk": disk, "analysis_bytes": an_b, "calendar": cal, "backtest": bt,
            "provenance": inp["provenance"],
            "lengths": pd.concat([inp["lengths_eval"].assign(role="eval"), inp["lengths_dev"].assign(role="dev")],
                                 ignore_index=True)}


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
    ap.add_argument("--data-dir", default=str(ROOT / "dataset"))
    ap.add_argument("--store", default=str(ROOT / "store"))
    ap.add_argument("--pilot-store", default=str(PILOT_STORE))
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
    try:                                 # D-08: le config da cui si leggono i fit hanno solo macchine dev
        dev = tg.load_dev_machines(args.dev)
        non_dev = sc.non_dev_machines(args.tuning_dir, dev, args.base)
        non_dev += [f"{TIMING_CFG.name}: {m}" for m in load_experiment(TIMING_CFG).data.machines if m not in set(dev)]
    except (ConfigError, ValueError, OSError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    if non_dev:
        print("errore: macchine non dev: " + "; ".join(non_dev), file=sys.stderr)
        return 2
    try:
        res = compute(collect(args))
    except (ConfigError, OSError, KeyError) as exc:
        print(f"errore: config o argomenti non validi: {exc}", file=sys.stderr)
        return 2
    except (co.CostError, ValueError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    res["provenance"] = {"commit": git.get("commit"), **res["provenance"]}
    out.mkdir(parents=True)
    tables = {"lengths": res["lengths"], "rates": res["rates"], "fits_estimate": res["fits"],
              "analyze": res["analyze"], "disk": res["disk"], "backtest": pd.DataFrame([res["backtest"]]),
              "calendar": res["calendar"]}
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    (out / "report.md").write_text(report_markdown(res), encoding="utf-8")
    print(f"fatto; report in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
