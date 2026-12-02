"""
Assemblaggio di RQ3 (F7 passo 9; D-73 P9 e nota del passo 9). Funzione pura.

Ingressi: il risultato di RQ2 (tabella lunga di Δ, sole righe ``included`` dei membri della famiglia) e la tabella per
macchina (descrittori dalle righe dell'unità rq2, ``descriptors.machine_descriptors``). Per ogni membro e descrittore:
ρ_W (entro gruppo) con IC di Fisher z (Bonett–Wright, n_eff = n − G) al livello 1 − α, più ρ su tutte le macchine e ρ
per gruppo (descrittivi). Si riportano anche le correlazioni tra i descrittori (tutte le coppie i < j: matrice 4 × 4 con
i quattro descrittori di D-43), descrittive e fuori dal conteggio. Nessuna correzione per molteplicità (esplorativo): il
numero di correlazioni (membri × descrittori) e l'avvertenza sulla potenza sono nelle uscite.
RQ3 è «non calcolabile» se RQ2 non lo è, o se un gruppo ha meno di ``rq3.min_machines_per_group`` macchine.

F10 passo 5 (note su D-43 e D-73): ``q_out`` e ``d_eff`` dalla tabella ``machines`` dell'esperimento primario. Le
macchine con ``d_eff_status = undefined_zero_trace`` escono solo dalle correlazioni con ``d_eff`` e sono contate
(``n_excluded_undefined``, ``undefined_descriptors`` in ``stats.json``); se dopo l'esclusione un gruppo ha meno di
``min_machines_per_group`` macchine, solo quella riga è ``not_computable_group_size`` (P2).
"""

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.stats import descriptors as ds
from src.stats import plan as sp

IDENTITY = ("model", "config_id", "window_time_agg", "sensor_agg", "normalizer")
METHOD = "fisher_bonett_wright"
COLUMNS = ("kind",) + IDENTITY + ("descriptor", "descriptor_2", "statistic", "method", "rho_w", "lower", "upper",
                                  "ci_level", "ci_status", "n", "n_eff", "n_excluded_undefined", "rho_overall",
                                  "rho_by_group", "inference")
RESULT_KEYS = ("rho_w", "lower", "upper", "ci_status", "n", "n_eff", "rho_overall", "rho_by_group")


@dataclass
class RQ3Result:
    status: str
    reason: Optional[str]
    rows: pd.DataFrame
    descriptors: pd.DataFrame
    stats_json: Dict[str, Any]


POWER_WARNING = ("potenza: le larghezze tipiche degli IC al 95 %, circa 0,76–0,88, vengono dalla simulazione del "
                 "disegno a 22 macchine (gruppi da 6, 7 e 9; docs/sim_spearman_ci.json), non dal campione corrente; "
                 "con meno macchine gli intervalli sono più larghi. In quel disegno |ρ_W| < ~0,4 ha spesso un IC che "
                 "comprende 0, e un IC che comprende 0 non è prova di assenza di associazione")


def _warnings(n_corr: int) -> List[str]:
    """Avvertenze di RQ3: nessun numero della simulazione è attribuito al campione corrente (passo 11-bis)."""
    return [f"nessuna correzione per molteplicità: {n_corr} correlazioni (membri × descrittori), analisi esplorativa",
            POWER_WARNING]


def _undefined(desc: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    """Macchine con almeno uno dei descrittori ``names`` non definito (C2)."""
    out = pd.Series(False, index=desc.index)
    for n in names:
        col = ds.STATUS_COLUMNS.get(n)
        if col is not None:
            out |= desc[col] != ds.DEFINED
    return out


def _correlation(x: np.ndarray, y: np.ndarray, groups: np.ndarray, undefined: np.ndarray, groups_all: Sequence[str],
                 k: int, level: float) -> Dict[str, Any]:
    """Una correlazione dopo l'esclusione delle macchine con un descrittore non definito (C2) e con la soglia di
    macchine per gruppo controllata su questa sola riga (P2)."""
    keep = ~undefined
    n_excl = int(undefined.sum())
    x, y, g = x[keep], y[keep], groups[keep]
    counts = {h: int((g == h).sum()) for h in groups_all}
    if n_excl and any(n < k for n in counts.values()):
        n = int(keep.sum())
        return {"rho_w": float("nan"), "lower": float("nan"), "upper": float("nan"),
                "ci_status": ds.NOT_COMPUTABLE_GROUP_SIZE, "n": n, "n_eff": n - len(set(g)),
                "rho_overall": float("nan"), "rho_by_group": {}, "n_excluded_undefined": n_excl}
    res = ds.correlate(x, y, g, level)
    return dict({c: res[c] for c in RESULT_KEYS}, n_excluded_undefined=n_excl)


def assemble_rq3(plan: sp.StatsPlan, rq2_result, mt: pd.DataFrame,
                 machines: Optional[pd.DataFrame] = None) -> RQ3Result:
    d = plan.to_dict()
    cfg = d["rq3"]
    if cfg is None:
        raise ValueError("il piano statistico non richiede RQ3")
    level = 1 - cfg["alpha"]
    family = d["rq2"]["family"]
    descriptors = list(cfg["descriptors"])
    wants_data = [x for x in descriptors if x in ds.DATA_DESCRIPTORS]
    if wants_data and machines is None:
        raise ds.DescriptorError(f"rq3 chiede {wants_data} ma l'esperimento primario non ha la tabella machines "
                                 "(analysis_code_version < 4; nota del passo 5 su D-73)")
    n_corr = len(family) * len(descriptors)
    base_json = {"method": METHOD, "statistic": cfg["statistic"], "alpha": cfg["alpha"], "ci_level": level,
                 "descriptors": descriptors, "n_correlations": n_corr, "inference": "exploratory",
                 "min_machines_per_group": cfg["min_machines_per_group"]}
    empty = pd.DataFrame(columns=list(COLUMNS))
    desc = ds.machine_descriptors(mt, machines)
    if rq2_result.status != "computable":
        reason = f"RQ2 non calcolabile ({rq2_result.reason}): RQ3 non calcolabile"
        return RQ3Result("not_computable", reason, empty, desc,
                         dict(base_json, status="not_computable", reason=reason, n_machines=0, n_per_group={},
                              warnings=[], undefined_descriptors={}))
    deltas = rq2_result.deltas
    inc = deltas[(deltas["status"] == "included") & (deltas["model_role"] == "compared")]
    machines_rq3 = sorted(set(inc["machine"]))
    dmap = desc.set_index("machine")
    groups_all = sorted(set(desc["group"]))
    counts = {g: int(sum(1 for m in machines_rq3 if dmap.loc[m, "group"] == g)) for g in groups_all}
    k = cfg["min_machines_per_group"]
    low = {g: n for g, n in counts.items() if n < k}
    warnings = _warnings(n_corr)
    undef_json = {n: sorted(m for m in machines_rq3 if dmap.loc[m, col] != ds.DEFINED)
                  for n, col in ds.STATUS_COLUMNS.items() if n in descriptors}
    if low:
        reason = "; ".join(f"gruppo {g}: {n} macchine < min_machines_per_group {k}" for g, n in low.items())
        return RQ3Result("not_computable", reason, empty, desc,
                         dict(base_json, status="not_computable", reason=reason, n_machines=len(machines_rq3),
                              n_per_group=counts, warnings=warnings, undefined_descriptors=undef_json))
    groups_rq3 = sorted(g for g in groups_all if counts[g] > 0)
    common = dict(statistic=cfg["statistic"], method=METHOD, ci_level=level, inference="exploratory")
    rows: List[Dict[str, Any]] = []
    for f in family:
        key = tuple(f[c] for c in IDENTITY)
        sub = inc[inc[list(IDENTITY)].apply(tuple, axis=1) == key].sort_values("machine", kind="mergesort")
        g = sub["group"].to_numpy()
        y = sub["delta"].to_numpy(dtype=float)
        sel = dmap.loc[sub["machine"]]
        for name in descriptors:
            und = _undefined(sel.reset_index(), [name]).to_numpy()
            res = _correlation(sel[name].to_numpy(dtype=float), y, g, und, groups_rq3, k, level)
            rows.append(dict(zip(IDENTITY, key), kind="delta", descriptor=name, descriptor_2=None, **common, **res))
    sel = dmap.loc[machines_rq3]
    for a, b in itertools.combinations(descriptors, 2):
        und = _undefined(sel.reset_index(), [a, b]).to_numpy()
        res = _correlation(sel[a].to_numpy(dtype=float), sel[b].to_numpy(dtype=float), sel["group"].to_numpy(), und,
                           groups_rq3, k, level)
        rows.append(dict({c: None for c in IDENTITY}, kind="descriptor_pair", descriptor=a, descriptor_2=b, **common,
                         **res))
    out = pd.DataFrame(rows, columns=list(COLUMNS))
    return RQ3Result("computable", None, out, desc,
                     dict(base_json, status="computable", reason=None, n_machines=len(machines_rq3),
                          n_per_group=counts, warnings=warnings, undefined_descriptors=undef_json))
