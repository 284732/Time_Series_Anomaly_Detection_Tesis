"""
Prova generale di F10 (passo 8f): SOLO TEMPI e funzionamento, MAI metriche (regola della misura dei tempi di F9, nota
su D-42 del 2026-12-01). Sola lettura dello store della prova (predefinito ``store_dryrun/``).

Stampa soltanto:
  * durate degli stadi dal registro dei run (``registry.csv``: righe ``started`` e finali dello stesso ``run_id``);
  * per i fit, da ``meta.json``: modello, macchina, seed, ``fit_seconds``, ``stopped_epoch`` (mai le loss);
  * per ogni analisi: righe, dimensioni dei file e livelli presenti contro il piano di analisi (nessun livello
    mancante), leggendo **solo colonne di chiave** (``usecols``; mai ``value`` né colonne derivate dalle label);
  * per ogni statistica: ``stats_id``, stato di ciascuna RQ, numero e dimensione dei file (mai ``warnings`` né valori);
  * per il report: elenco dei file con le dimensioni (mai il contenuto).

    python scripts/f10_dryrun_timings.py [--store store_dryrun] [--plan configs/analysis/official.yaml]
                                         [--report-dir reports_local/f10_dryrun]

Non coperto dalla regola «nessun valore» solo il testo dei messaggi d'errore di pandas o del sistema.
"""

import argparse
import csv
import gzip
import io
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.pipeline import table_schema as ts  # noqa: E402
from src.utils import analysis_plan as ap  # noqa: E402

# Colonne che si possono leggere: identità e livelli. Tutte le altre (value, nan_reason, prevalence, n_events,
# n_eval_points, n_cal_points, diagnostic, ...) non si caricano mai.
KEY_COLUMNS = {
    "free": ("machine", "model", "seed", "scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg",
             "metric"),
    "thr": ("machine", "model", "seed", "scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg",
            "metric", "threshold_policy", "threshold_level", "n_past", "pa"),
}
TERMINAL = ("completed", "failed", "interrupted")
# guardia indipendente da KEY_COLUMNS: le sole colonne che read_keys accetta, qualunque cosa chieda il chiamante
ALLOWED_COLUMNS = frozenset({"machine", "model", "seed", "scenario", "window_time_agg", "sensor_agg", "normalizer",
                             "ts_agg", "metric", "threshold_policy", "threshold_level", "n_past", "pa"})


def read_keys(path: Path, table: str) -> pd.DataFrame:
    """Unico punto di lettura delle tabelle: solo colonne di chiave, come testo."""
    cols = list(KEY_COLUMNS[table])
    bad = sorted(set(cols) - ALLOWED_COLUMNS)
    if bad or not set(cols) <= set(ts.columns(table)):
        raise RuntimeError(f"colonne non di chiave richieste: {bad or cols}")
    data = gzip.decompress(path.read_bytes())
    return pd.read_csv(io.BytesIO(data), usecols=cols, dtype=str, keep_default_na=False, low_memory=False)


# ---------------------------------------------------------------- registro
def stage_durations(store: Path) -> List[Dict[str, str]]:
    reg = store / "registry.csv"
    if not reg.is_file():
        return []
    with open(reg, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    start = {r["run_id"]: r for r in rows if r["status"] == "started"}
    out = []
    for r in rows:
        if r["status"] in TERMINAL and r["run_id"] in start:
            t0 = datetime.fromisoformat(start[r["run_id"]]["timestamp_utc"].replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(r["timestamp_utc"].replace("Z", "+00:00"))
            out.append({"experiment": r["experiment"], "stage": r["stage"], "run_id": r["run_id"],
                        "status": r["status"], "commit": r["commit"][:7], "dirty": r["dirty"],
                        "seconds": f"{(t1 - t0).total_seconds():.1f}"})
    return out


# ---------------------------------------------------------------- fit
def fit_timings(store: Path) -> List[Dict]:
    out = []
    for meta in sorted((store / "fits").glob("*/meta.json")):
        d = json.loads(meta.read_text(encoding="utf-8"))
        fi = d.get("fit_info") or {}
        out.append({"experiment": (d.get("created_by") or {}).get("experiment"), "model": (d.get("model") or {}).get(
            "name"), "machine": d.get("machine"), "seed": (d.get("fit_payload") or {}).get("seed"),
            "status": d.get("status"), "fit_seconds": fi.get("fit_seconds"), "stopped_epoch": fi.get("stopped_epoch")})
    return out


def summarize_fits(fits: Sequence[Dict]) -> List[str]:
    lines = []
    by = defaultdict(list)
    for f in fits:
        by[(f["experiment"], f["model"])].append(f)
    for (exp, model), fs in sorted(by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        secs = [f["fit_seconds"] for f in fs if isinstance(f["fit_seconds"], (int, float))]
        per_ep = [f["fit_seconds"] / f["stopped_epoch"] for f in fs
                  if isinstance(f["fit_seconds"], (int, float)) and f["stopped_epoch"]]
        eps = [f["stopped_epoch"] for f in fs if f["stopped_epoch"]]
        lines.append(f"  {exp} {model}: fit {len(fs)}, somma {sum(secs):.1f} s"
                     + (f", mediana s/epoca {statistics.median(per_ep):.2f}" if per_ep else "")
                     + (f", epoche di stop {min(eps)}-{max(eps)}" if eps else ""))
    return lines


# ---------------------------------------------------------------- livelli delle analisi
def expected_levels(plan: ap.AnalysisPlan) -> Dict[str, Dict[str, set]]:
    """Livelli del piano che devono comparire almeno una volta in ciascuna tabella."""
    common = {
        "scenario": set(plan.scenarios),
        "window_time_agg": set(plan.window_time_aggs),
        "sensor_agg": {s for s, _ in plan.scorings},
        "normalizer": {n for _, n in plan.scorings},
        "ts_agg": set(plan.ts_aggs),
    }
    pol = {"static_pct": {f"static_pct|{float(lv)}|" for lv in plan.static_pct}}
    for name in ("roll_quantile", "roll_robust_z"):
        pol[name] = {f"{name}|{float(lv)}|{int(n)}" for lv, n in getattr(plan, name)}
    if plan.oracle:
        pol["oracle"] = {"oracle||"}
    thr = dict(common, threshold={x for s in pol.values() for x in s},
               pa_true={p for p in plan.pa})
    return {"free": common, "thr": thr}


def _threshold_keys(df: pd.DataFrame) -> set:
    lv = df["threshold_level"].map(lambda v: "" if v == "" else str(float(v)))
    npast = df["n_past"].map(lambda v: "" if v == "" else str(int(float(v))))
    return set(df["threshold_policy"] + "|" + lv + "|" + npast)


def missing_levels(df: pd.DataFrame, table: str, plan: ap.AnalysisPlan) -> Dict[str, List[str]]:
    exp = expected_levels(plan)[table]
    found = {c: set(df[c]) for c in ("scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg")}
    if table == "thr":
        found["threshold"] = _threshold_keys(df)
        found["pa_true"] = set(df.loc[df["pa"] == "True", "threshold_policy"])
    return {k: sorted(map(str, exp[k] - found[k])) for k in exp if exp[k] - found[k]}


def analysis_report(store: Path, plan: ap.AnalysisPlan) -> List[str]:
    lines = []
    for adir in sorted(store.glob("runs/*/*/analyses/*")):
        lines.append(f"  analisi {adir.parent.parent.name}/{adir.name}:")
        for table in ("free", "thr"):
            p = adir / "tables" / f"{table}.csv.gz"
            if not p.is_file():
                lines.append(f"    {table}: assente")
                continue
            df = read_keys(p, table)
            miss = missing_levels(df, table, plan)
            lines.append(f"    {table}: righe {len(df)}, {p.stat().st_size} byte, macchine {sorted(set(df['machine']))}, "
                         f"modelli {len(set(df['model']))}, seed {sorted(set(df['seed']))}; livelli mancanti: "
                         + ("nessuno" if not miss else json.dumps(miss, ensure_ascii=False)))
    return lines


# ---------------------------------------------------------------- statistiche e report
def stats_report(store: Path) -> List[str]:
    lines = []
    for sj in sorted(store.glob("stats/*/stats.json")):
        doc = json.loads(sj.read_text(encoding="utf-8"))
        rq = doc.get("rq") or {}
        files = [p for p in sj.parent.rglob("*") if p.is_file()]
        states = ", ".join(f"{k}={(rq.get(k) or {}).get('status')}" for k in sorted(rq))
        lines.append(f"  {sj.parent.name}: {states}; file {len(files)}, {sum(p.stat().st_size for p in files)} byte")
    return lines


def report_files(report_dir: Path) -> List[str]:
    if not report_dir.is_dir():
        return [f"  {report_dir}: assente"]
    return [f"  {p.relative_to(report_dir).as_posix()}: {p.stat().st_size} byte"
            for p in sorted(report_dir.rglob("*")) if p.is_file()]


def main(argv: Iterable[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Prova generale di F10 (8f): solo tempi e funzionamento")
    parser.add_argument("--store", default="store_dryrun")
    parser.add_argument("--plan", default="configs/analysis/official.yaml")
    parser.add_argument("--report-dir", default="reports_local/f10_dryrun")
    args = parser.parse_args(argv)
    store = Path(args.store)
    if store.resolve().name in ("store", "store_official"):
        print(f"errore: {store} non è lo store della prova", file=sys.stderr)
        return 2
    plan = ap.load_analysis_plan(args.plan)
    print(f"store {store} (solo tempi e funzionamento, nessuna metrica)")
    print("durate degli stadi (registro):")
    for r in stage_durations(store):
        print(f"  {r['experiment']} {r['stage']} {r['status']} {r['seconds']} s (run {r['run_id']}, commit "
              f"{r['commit']}, dirty {r['dirty']})")
    fits = fit_timings(store)
    print(f"fit: {len(fits)} (stati {sorted({str(f['status']) for f in fits})})")
    for line in summarize_fits(fits):
        print(line)
    print("analisi:")
    for line in analysis_report(store, plan):
        print(line)
    print("statistiche:")
    for line in stats_report(store):
        print(line)
    print(f"report ({args.report_dir}):")
    for line in report_files(Path(args.report_dir)):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
