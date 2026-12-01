"""
Costo, disco e calendario di F11 (F9 passo 8; piano approvato il 2026-12-01, sezione F9 di ``piano_operativo.md``).

Solo stime, nessuna metrica e nessun dato oltre alle lunghezze di train e test (conteggio di righe, nessuna label).
  * Fit: tassi dai fit del punto selezionato (``meta.json``: ``timings``, ``fit_info.stopped_epoch``,
    ``fit_info.n_fit_samples``, ``segments``). Adattamento dichiarato della regola del 2026-11-30: secondi per epoca
    (o ``fit_seconds`` dei modelli senza epoche) normalizzati per unità di fit (finestre; punti per la PCA puntuale) e
    ``residual_seconds`` per punto di train + test; mediane, moltiplicate per le unità di ogni macchina.
  * Scenari: ``lower`` (secondi per epoca del pilota), ``main`` (regola adattata), ``main_x1.25`` (correzione
    empirica del passo 5, non una regola), ``cap`` (tutti i fit addestrati al tetto di epoche) e ``cap_x1.25``.
  * ``analyze``: coefficienti del passo 6 (secondi per fit × punto di cal + test; statica + k × per coppia mobile).
  * Disco: quota fissa per fit e quota per punto di train + test (residui), per modello; analisi scalate per fit.
  * Calendario: esperimenti in serie, ore al giorno, date d'inizio, margine sul tempo di fit.
"""

import datetime as _dt
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.segments import segment_bounds

SEEDS_OFFICIAL = 5                    # D-09: seed per i modelli con seed nei run ufficiali
CORRECTION = 1.25                     # passo 5: effettivo / stimato del fit 70/15/15 (correzione empirica)
FIT_MARGIN = 0.10                     # margine dichiarato sul tempo di fit per rilanci e interruzioni
K_PAIRS = (0, 2, 4, 8)                # coppie di soglie mobili del piano di analisi (parametro)
TIMING_PAIRS = 8                      # coppie mobili di configs/analysis/timing_with_rolling.yaml
HOURS_PER_DAY = (24, 16, 10)
START_DATES = ("2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06")
DEADLINES = ("2026-12-10", "2026-12-15")   # opzione 1 di D-75; metà dicembre (fine giornata)
N_EXPERIMENTS = (1, 2, 3)             # ufficiale + 0, 1, 2 livelli di scaler di RQ1b (D-42 aperta)
RESIDUAL_FILES = ("residuals.npz", "residuals.json")
SCENARIOS = ("lower", "main", "main_x1.25", "cap", "cap_x1.25")
CALENDAR_SCENARIO = "main_x1.25"


class CostError(ValueError):
    """Ingressi incoerenti (unità di fit miste, fit non completi, tassi mancanti)."""


# ---------------------------------------------------------------- lunghezze (solo conteggio di righe)
def count_lines(path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for _ in fh)


def machine_lengths(data_dir, machines: Sequence[str], split, window_size: int, train_step: int) -> pd.DataFrame:
    """Lunghezze e segmenti: legge solo ``train/<m>.txt`` e ``test/<m>.txt`` come conteggio di righe (mai le label)."""
    rows = []
    for m in machines:
        n_train = count_lines(Path(data_dir) / "train" / f"{m}.txt")
        n_test = count_lines(Path(data_dir) / "test" / f"{m}.txt")
        sg = segment_bounds(n_train, n_test, split, window_size)
        fit_len = len(sg.fit)
        rows.append({"machine": m, "n_train": n_train, "n_test": n_test, "fit_len": fit_len, "cal_len": len(sg.cal),
                     "test_len": len(sg.test), "fit_windows": (fit_len - window_size) // train_step + 1,
                     "fit_points": fit_len})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tassi dai meta.json
def fit_records(fit_keys: Iterable[str], read_meta: Callable[[str], Optional[Mapping[str, Any]]],
                window_size: int, train_step: int) -> pd.DataFrame:
    """Una riga per fit: tempi, epoche, unità di fit e lunghezze, dal solo ``meta.json`` (nessuna metrica)."""
    rows = []
    for key in fit_keys:
        meta = read_meta(key)
        if meta is None or meta.get("status") != "complete":
            raise CostError(f"fit {key}: meta.json mancante o fit non completo")
        fi, sg, tm = meta["fit_info"], meta["segments"], meta["timings"]
        fit_len = sg["fit"][1] - sg["fit"][0]
        n = int(fi["n_fit_samples"])
        if n == fit_len:
            unit = "points"
        elif n == (fit_len - window_size) // train_step + 1:
            unit = "windows"
        else:
            raise CostError(f"fit {key}: n_fit_samples {n} né punti né finestre di fit")
        stopped = fi.get("stopped_epoch")
        model = meta["model"]
        rows.append({"fit_key": key, "machine": meta["machine"], "model": model["name"], "seed": meta.get("seed"),
                     "deterministic": bool(model["deterministic"]), "trained": bool(stopped),
                     "stopped_epoch": int(stopped) if stopped else 0, "unit": unit, "n_units": n,
                     "n_points": int(sg["n_train"]) + int(sg["n_test"]),
                     "fit_seconds": float(tm["fit_seconds"]), "residual_seconds": float(tm["residual_seconds"])})
    return pd.DataFrame(rows)


def rates(records: pd.DataFrame) -> pd.DataFrame:
    """Per modello: tasso di fit (secondi per epoca e unità, o per unità senza epoche), epoche mediane, tasso dei
    residui per punto; mediane sui fit (regola del 2026-11-30, adattata per unità)."""
    out = []
    for model, g in records.groupby("model", sort=True):
        if g["unit"].nunique() != 1 or g["trained"].nunique() != 1 or g["deterministic"].nunique() != 1:
            raise CostError(f"{model}: fit con unità, addestramento o determinismo misti")
        trained = bool(g["trained"].iloc[0])
        per = g["fit_seconds"] / (g["n_units"] * (g["stopped_epoch"] if trained else 1))
        out.append({"model": model, "trained": trained, "deterministic": bool(g["deterministic"].iloc[0]),
                    "unit": g["unit"].iloc[0], "n_fits": int(len(g)), "fit_rate": float(np.median(per)),
                    "epochs": float(np.median(g["stopped_epoch"])) if trained else 0.0,
                    "residual_rate": float(np.median(g["residual_seconds"] / g["n_points"]))})
    return pd.DataFrame(out)


def pilot_rates(pilot_records: pd.DataFrame) -> Dict[str, float]:
    """Secondi per epoca e unità del pilota, mediana per modello (solo modelli addestrati)."""
    tr = pilot_records[pilot_records["trained"]]
    return {m: float(np.median(g["fit_seconds"] / (g["n_units"] * g["stopped_epoch"])))
            for m, g in tr.groupby("model", sort=True)}


# ---------------------------------------------------------------- stima dei fit
def estimate_fits(rt: pd.DataFrame, lengths: pd.DataFrame, pilot: Mapping[str, float], max_epochs: int,
                  seeds: int = SEEDS_OFFICIAL, correction: float = CORRECTION) -> pd.DataFrame:
    """Secondi a muro per modello e scenario su tutte le macchine di ``lengths`` (somma dei fit, in serie)."""
    rows = []
    for _, r in rt.iterrows():
        units = lengths["fit_points" if r["unit"] == "points" else "fit_windows"].to_numpy(float)
        points = (lengths["n_train"] + lengths["n_test"]).to_numpy(float)
        n_seeds = 1 if r["deterministic"] else seeds
        resid = float((r["residual_rate"] * points).sum()) * n_seeds
        if r["trained"]:
            if r["model"] not in pilot:
                raise CostError(f"{r['model']}: nessun tasso del pilota per il limite inferiore")
            fit = {"lower": pilot[r["model"]] * r["epochs"], "main": r["fit_rate"] * r["epochs"],
                   "cap": r["fit_rate"] * max_epochs}
            fit = {k: float((v * units).sum()) * n_seeds for k, v in fit.items()}
        else:
            base = float((r["fit_rate"] * units).sum()) * n_seeds
            fit = {"lower": base, "main": base, "cap": base}
        sec = {"lower": fit["lower"] + resid, "main": fit["main"] + resid, "cap": fit["cap"] + resid}
        sec["main_x1.25"] = sec["main"] * correction
        sec["cap_x1.25"] = sec["cap"] * correction
        rows.append({"model": r["model"], "n_fits": int(len(lengths) * n_seeds), "residual_seconds": resid,
                     **{f"seconds_{s}": sec[s] for s in SCENARIOS}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- analyze (coefficienti del passo 6)
def analyze_coefficients(seconds_without: float, seconds_with: float, units_dev: float,
                         pairs: int = TIMING_PAIRS) -> Dict[str, float]:
    """Secondi per fit × punto di cal + test: parte statica e per coppia mobile (costo lineare, ipotesi)."""
    return {"static": seconds_without / units_dev, "per_pair": (seconds_with - seconds_without) / pairs / units_dev}


def analyze_seconds(coef: Mapping[str, float], units: float, k: int) -> float:
    return units * (coef["static"] + k * coef["per_pair"])


def analysis_units(lengths: pd.DataFrame, fits_per_machine: int) -> float:
    """Unità di analyze = fit × punti di cal + test (stimatore a rapporto del passo 6)."""
    return float(fits_per_machine * (lengths["cal_len"] + lengths["test_len"]).sum())


# ---------------------------------------------------------------- disco
def fit_dir_sizes(fit_dir: Path) -> Dict[str, int]:
    """Byte dei residui e del resto in una cartella di fit (sola lettura delle dimensioni)."""
    resid = fixed = 0
    for p in Path(fit_dir).rglob("*"):
        if p.is_file():
            if p.name in RESIDUAL_FILES:
                resid += p.stat().st_size
            else:
                fixed += p.stat().st_size
    return {"residual_bytes": resid, "fixed_bytes": fixed}


def disk_rates(records: pd.DataFrame, sizes: Mapping[str, Mapping[str, int]]) -> pd.DataFrame:
    """Per modello: mediana dei byte fissi per fit e dei byte dei residui per punto di train + test."""
    rows = []
    for model, g in records.groupby("model", sort=True):
        fixed = [sizes[k]["fixed_bytes"] for k in g["fit_key"]]
        per_pt = [sizes[k]["residual_bytes"] / n for k, n in zip(g["fit_key"], g["n_points"])]
        rows.append({"model": model, "fixed_bytes": float(np.median(fixed)),
                     "residual_bytes_per_point": float(np.median(per_pt))})
    return pd.DataFrame(rows)


def estimate_disk(dr: pd.DataFrame, rt: pd.DataFrame, lengths: pd.DataFrame, seeds: int = SEEDS_OFFICIAL
                  ) -> pd.DataFrame:
    det = dict(zip(rt["model"], rt["deterministic"]))
    points = float((lengths["n_train"] + lengths["n_test"]).sum())
    rows = []
    for _, r in dr.iterrows():
        n_seeds = 1 if det[r["model"]] else seeds
        b = (r["fixed_bytes"] * len(lengths) + r["residual_bytes_per_point"] * points) * n_seeds
        rows.append({"model": r["model"], "bytes": float(b)})
    return pd.DataFrame(rows)


def analysis_disk_bytes(bytes_without: float, bytes_with: float, k: int, fit_ratio: float,
                        pairs: int = TIMING_PAIRS) -> float:
    """Dimensione di un'analisi di F11: interpolazione in k tra le due analisi del passo 6, scalata per i fit."""
    return (bytes_without + k * (bytes_with - bytes_without) / pairs) * fit_ratio


# ---------------------------------------------------------------- calendario
def _date(s: str) -> _dt.datetime:
    return _dt.datetime.strptime(s, "%Y-%m-%d")


def calendar(fit_hours: float, analyze_hours: Mapping[int, float], *, n_experiments: Sequence[int] = N_EXPERIMENTS,
             hours_per_day: Sequence[int] = HOURS_PER_DAY, start_dates: Sequence[str] = START_DATES,
             deadlines: Sequence[str] = DEADLINES, margin: float = FIT_MARGIN) -> pd.DataFrame:
    """Ore a muro per esperimento = fit (con o senza margine) + analyze(k); esperimenti in serie; inizio alle
    00:00 della data d'inizio; scadenze a fine giornata; margine in giorni (positivo = in anticipo)."""
    rows = []
    for n in n_experiments:
        for with_margin in (False, True):
            for k, ah in sorted(analyze_hours.items()):
                hours = n * (fit_hours * (1 + margin if with_margin else 1) + ah)
                for hpd in hours_per_day:
                    days = hours / hpd
                    for start in start_dates:
                        end = _date(start) + _dt.timedelta(days=days)
                        row = {"n_experiments": n, "fit_margin": margin if with_margin else 0.0, "k_pairs": k,
                               "hours": hours, "hours_per_day": hpd, "days_needed": days, "start": start,
                               "end": end.strftime("%Y-%m-%d %H:%M")}
                        for dl in deadlines:
                            limit = _date(dl) + _dt.timedelta(days=1)
                            row[f"margin_days_{dl}"] = (limit - end).total_seconds() / 86400
                        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- back-test (70/15/15 del passo 5)
def backtest(rt: pd.DataFrame, actual: pd.DataFrame, wall_seconds: float) -> Dict[str, float]:
    """Stima della regola adattata sui fit effettivi del 70/15/15 (stesse unità e punti), con le epoche del
    60/20/20 (come al passo 5) e con quelle effettive, contro la somma dei tempi e contro la durata a muro."""
    r = rt.set_index("model")
    est60 = est_act = 0.0
    for _, a in actual.iterrows():
        m = r.loc[a["model"]]
        resid = m["residual_rate"] * a["n_points"]
        if m["trained"]:
            est60 += m["fit_rate"] * a["n_units"] * m["epochs"] + resid
            est_act += m["fit_rate"] * a["n_units"] * a["stopped_epoch"] + resid
        else:
            base = m["fit_rate"] * a["n_units"] + resid
            est60 += base
            est_act += base
    total = float((actual["fit_seconds"] + actual["residual_seconds"]).sum())
    return {"estimate_epochs_60_20_20": est60, "estimate_actual_epochs": est_act, "actual_fit_seconds_sum": total,
            "actual_wall_seconds": wall_seconds, "wall_over_estimate": wall_seconds / est60,
            "sum_over_estimate_actual_epochs": total / est_act, "estimate_actual_over_estimate_60": est_act / est60,
            "wall_over_sum": wall_seconds / total}


def registry_duration(rows: Sequence[Mapping[str, str]], run_id: str) -> float:
    """Secondi tra ``started`` e ``completed`` di un run del registro."""
    t = {r["status"]: r["timestamp_utc"] for r in rows if r["run_id"] == run_id}
    if "started" not in t or "completed" not in t:
        raise CostError(f"run {run_id}: righe started/completed mancanti nel registro")
    f = "%Y-%m-%dT%H:%M:%S.%fZ"
    return (_dt.datetime.strptime(t["completed"], f) - _dt.datetime.strptime(t["started"], f)).total_seconds()


def assumptions() -> List[str]:
    return [
        "Nessun dato oltre alle lunghezze di train e test (conteggio di righe, nessuna label); tempi da meta.json, "
        "tabelle fits e registro; nessuna metrica.",
        "Adattamento dichiarato della regola del 2026-11-30: tassi normalizzati per unità di fit (finestre; punti per "
        "la PCA puntuale) e residui per punto di train + test; mediane moltiplicate per le unità di ogni macchina.",
        f"Colonna × {CORRECTION}: correzione empirica del passo 5 (70/15/15), non una regola; usata per il calendario.",
        "Rallentamento a schermo spento non assorbito dalla mediana: condizione di F11 = PC acceso giorno e notte, "
        "schermo acceso, «Prestazioni migliori», nessun carico pesante.",
        "Tasso per unità costante tra macchine; epoche delle macchine di valutazione come mediana delle dev; 5 seed "
        "anche per gli AE non addestrati; residui su disco lineari nei punti; una sola misura per sorgente.",
        "analyze: costo lineare nel numero di coppie di soglie mobili; stats e report trascurabili.",
        "Esperimenti in serie (lock esclusivo); ogni livello di scaler rifà tutti i fit (lo scaler entra nel "
        "fit_key).",
    ]
