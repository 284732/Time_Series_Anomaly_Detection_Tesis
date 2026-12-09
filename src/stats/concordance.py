"""
Concordanza tra metriche di RQ1a (D-78; D-12, D-25; F10 passo 8b). Funzione pura sulla tabella per macchina.

Unità ``rq1a_concordance/<metrica>`` (passo 3, ``filters.plan_units``): una per metrica del piano, dall'esperimento
primario, nella configurazione c0 fissata (scenario ``primary``, ``ts_agg = last``, ``pa`` falso; per le metriche della
tabella thr la soglia statica del piano), ogni modello alla sua terna. Valori per macchina mediati sui seed dopo i filtri
di D-44 (``aggregate.machine_table``).

Per ogni coppia di metriche (A, B), A < B in ordine di nome:
  * macchine della coppia: quelle con tutti i modelli definiti (valore finito) per entrambe le metriche; le altre si
    elencano con le celle mancanti (``metrica:modello``) o ``absent_after_filters``;
  * r_K = τ-b di Kendall per macchina tra il ranking dei modelli con A e quello con B (``ranking.tau_by_machine``,
    variante b; un ranking tutto in pari merito dà ``undefined_all_tied``, mai scartato), riassunti della distribuzione;
  * r_K tra i ranking delle medie, con le medie calcolate sulle macchine della coppia;
  * inversioni di segno rispetto al riferimento: Δ_A = A(m) − A(rif.), Δ_B = B(m) − B(rif.) per macchina; inversione
    se i segni sono strettamente opposti, Δ = 0 esatto in una delle due = pareggio, contato a parte; stessa regola per
    il Δ medio sulle macchine della coppia.
Tutto ``exploratory``: nessun IC né p-value, fuori dalla molteplicità. Il confronto è tra ranking e segni, quindi non
dipende dalle scale delle metriche; per questo il piano ammette solo metriche «più alto è meglio».
"""

import itertools
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.stats import plan as sp
from src.stats import ranking as rk

RQ = "rq1a_concordance"
UNIT_PREFIX = f"{RQ}/"
EXPLORATORY = "exploratory"
ABSENT = "absent_after_filters"
NO_MACHINES = "undefined_no_machines"
IDENTITY = ("model", "config_id", "window_time_agg", "sensor_agg", "normalizer")
PAIR = ["metric_a", "metric_b"]
TAU_COLUMNS = PAIR + ["machine", "group", "tau_b", "status", "inference"]
SUMMARY_COLUMNS = PAIR + ["mean", "median", "min", "q25", "q75", "n_defined", "n_undefined", "n_machines",
                          "n_machines_excluded", "inference"]
MEANS_COLUMNS = PAIR + ["tau_b", "status", "n_machines", "inference"]
INVERSION_COLUMNS = list(IDENTITY) + ["model_role"] + PAIR + ["n_inverted", "n_kept", "n_tie", "n_machines",
                                                              "share_inverted", "share_tie", "inference"]
MEAN_INVERSION_COLUMNS = list(IDENTITY) + ["model_role"] + PAIR + ["mean_delta_a", "mean_delta_b", "sign",
                                                                   "n_machines", "inference"]
TABLES = ("concordance_tau", "concordance_tau_summary", "concordance_tau_means", "concordance_inversions",
          "concordance_mean_inversions")


@dataclass
class ConcordanceResult:
    tables: Dict[str, pd.DataFrame]
    stats_json: Dict[str, Any]


def unit_id(metric: str) -> str:
    return f"{UNIT_PREFIX}{metric}"


def _key(r: Mapping[str, Any]) -> Tuple[str, ...]:
    return tuple(r[c] for c in IDENTITY)


def _labels(models: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, ...], str]:
    """Etichetta interna di un modello: il nome, oppure ``nome:config_id`` se il nome compare più volte."""
    names = [m["model"] for m in models]
    return {_key(m): (m["model"] if names.count(m["model"]) == 1 else f"{m['model']}:{m['config_id']}")
            for m in models}


def _values(mt: pd.DataFrame, metric: str, labels: Mapping[Tuple[str, ...], str]) -> Dict[str, Dict[str, float]]:
    """{macchina: {etichetta: valore}} dell'unità della metrica, solo valori finiti dei modelli dichiarati."""
    sub = mt[mt["unit"] == unit_id(metric)]
    out: Dict[str, Dict[str, float]] = {}
    for _, r in sub.iterrows():
        lab = labels.get(_key(r))
        v = r["value_mean"]
        if lab is None or v is None or not np.isfinite(v):
            continue
        out.setdefault(r["machine"], {})[lab] = float(v)
    return out


def _long(vals: Mapping[str, Mapping[str, float]], machines: Sequence[str], config: Any) -> pd.DataFrame:
    rows = [{"config": config, "machine": m, "model": lab, "value_mean": v}
            for m in machines for lab, v in sorted(vals[m].items())]
    return pd.DataFrame(rows, columns=["config", "machine", "model", "value_mean"])


def assemble_concordance(plan: sp.StatsPlan, mt: pd.DataFrame, machines: Sequence[str]) -> ConcordanceResult:
    """Concordanza completa (vedi il docstring del modulo). ``machines``: macchine dell'esperimento primario, per
    elencare anche quelle tolte dai filtri."""
    d = plan.to_dict()
    conc = None if d["rq1a"] is None else d["rq1a"]["metric_concordance"]
    if conc is None:
        raise ValueError("il piano statistico non richiede la concordanza tra metriche")
    models = conc["models"]
    labels = _labels(models)
    ident_of = {lab: k for k, lab in labels.items()}
    ref = labels[_key(conc["reference"])]
    order = sorted(labels.values())
    metrics = conc["metrics"]
    vals = {m: _values(mt, m, labels) for m in metrics}
    groups = {}
    for _, r in mt[mt["unit"].isin([unit_id(m) for m in metrics])].iterrows():
        groups[r["machine"]] = r["group"]
    universe = sorted(set(machines) | set(groups))

    tau_rows, summ_rows, mean_rows, inv_rows, minv_rows, pairs = [], [], [], [], [], []
    for a, b in itertools.combinations(metrics, 2):
        kept, excluded = [], []
        for m in universe:
            missing = [f"{x}:{lab}" for x in (a, b) for lab in order if lab not in vals[x].get(m, {})]
            if m not in vals[a] and m not in vals[b]:
                missing = [ABSENT]
            if missing:
                excluded.append({"machine": m, "missing": missing})
            else:
                kept.append(m)
        pairs.append({"metric_a": a, "metric_b": b, "n_machines": len(kept), "machines": kept,
                      "n_machines_excluded": len(excluded), "excluded": excluded})
        pair = {"metric_a": a, "metric_b": b}
        if kept:
            c0 = _long(vals[a], kept, a)[["machine", "model", "value_mean"]]
            other = _long(vals[b], kept, b)
            tau = rk.tau_by_machine(other, c0)
            for _, r in tau.iterrows():
                tau_rows.append(dict(pair, machine=r["machine"], group=groups.get(r["machine"]), tau_b=r["tau_b"],
                                     status=r["status"], inference=EXPLORATORY))
            s = rk.tau_summary(tau).iloc[0].to_dict()
            tm = rk.tau_of_means(other, c0).iloc[0]
            mean_rows.append(dict(pair, tau_b=tm["tau_b"], status=tm["status"], n_machines=len(kept),
                                  inference=EXPLORATORY))
        else:
            s = {"mean": np.nan, "median": np.nan, "min": np.nan, "q25": np.nan, "q75": np.nan, "n_defined": 0,
                 "n_undefined": 0}
            mean_rows.append(dict(pair, tau_b=np.nan, status=NO_MACHINES, n_machines=0, inference=EXPLORATORY))
        summ_rows.append(dict(pair, **{k: s[k] for k in ("mean", "median", "min", "q25", "q75", "n_defined",
                                                         "n_undefined")},
                              n_machines=len(kept), n_machines_excluded=len(excluded), inference=EXPLORATORY))
        for lab in [x for x in order if x != ref]:
            cnt = {"inverted": 0, "kept": 0, "tie": 0}
            da = [vals[a][m][lab] - vals[a][m][ref] for m in kept]
            db = [vals[b][m][lab] - vals[b][m][ref] for m in kept]
            for x, y in zip(da, db):
                cnt[rk._classify(x, y)] += 1
            n = len(kept)
            ident = dict(zip(IDENTITY, ident_of[lab]), model_role="compared")
            inv_rows.append(dict(ident, **pair, n_inverted=cnt["inverted"], n_kept=cnt["kept"], n_tie=cnt["tie"],
                                 n_machines=n, share_inverted=cnt["inverted"] / n if n else np.nan,
                                 share_tie=cnt["tie"] / n if n else np.nan, inference=EXPLORATORY))
            ma = float(np.mean(da)) if n else np.nan
            mb = float(np.mean(db)) if n else np.nan
            minv_rows.append(dict(ident, **pair, mean_delta_a=ma, mean_delta_b=mb,
                                  sign=rk._classify(ma, mb) if n else None, n_machines=n, inference=EXPLORATORY))
    tables = {
        "concordance_tau": pd.DataFrame(tau_rows, columns=TAU_COLUMNS),
        "concordance_tau_summary": pd.DataFrame(summ_rows, columns=SUMMARY_COLUMNS),
        "concordance_tau_means": pd.DataFrame(mean_rows, columns=MEANS_COLUMNS),
        "concordance_inversions": pd.DataFrame(inv_rows, columns=INVERSION_COLUMNS),
        "concordance_mean_inversions": pd.DataFrame(minv_rows, columns=MEAN_INVERSION_COLUMNS),
    }
    stats_json = {
        "inference": EXPLORATORY, "statistic": "kendall_tau_b (r_K)", "metrics": list(metrics),
        "threshold": conc["threshold"], "models": models, "reference": conc["reference"],
        "experiment": plan.primary_experiment, "fixed": dict(sp.FIXED["concordance"]), "pairs": pairs,
    }
    return ConcordanceResult(tables, stats_json)
