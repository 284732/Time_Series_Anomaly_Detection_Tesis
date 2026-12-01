"""
Precisione attesa degli IC di RQ2 (F9 passo 7; piano approvato il 2026-12-01, sezione F9 di ``piano_operativo.md``).

Solo descrittiva: semilarghezza attesa dell'IC bootstrap-t stratificato di D-76 in funzione della deviazione standard
dei Δ per macchina, e confronto con δ. L'esito non può portare a cambiare δ, α, m o il metodo di RQ2: se la
semilarghezza attesa supera δ, si dichiara come limite di precisione prima dei run ufficiali.

  * metodo: ``resample_indices`` e ``bootstrap_t_interval`` di ``src/stats/bootstrap.py``, chiamate senza modifiche;
    strati 6/7/9 (numerosità delle macchine di valutazione ricavate dalla config, nessun loro dato); livello
    1 − α/m; una sola matrice di indici da seed fisso, condivisa dalle repliche come nel run vero;
  * modello generativo (dichiarato prima): Δ_i = σ_g(i)·ε_i, ε_i indipendenti a media 0 e varianza 1; media ed
    effetti di gruppo non influiscono sulla semilarghezza (ricampionamento e varianze dentro gli strati); σ =
    deviazione standard dentro i gruppi, combinata con pesi nₕ − 1;
  * h = (upper − lower)/2 scala esattamente con σ: si simula a σ = 1 per forma (κ = E[h]) e la griglia si calcola
    con chiamate vere sugli stessi valori standardizzati moltiplicati per σ (verifica della linearità);
  * stati di ogni replica: ``bootstrap_t``, ``degenerate`` (IC [θ̂, θ̂] restituito dalla funzione: resta nei
    riepiloghi con h = 0), ``error`` (``BootstrapError``: nessun IC; contato e riportato, mai escluso in silenzio).
Nessuna probabilità degli esiti di RQ2 e nessun uso delle medie dei Δ delle dev.
"""

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as _st

from src.stats import bootstrap as bs

ALPHA = 0.05                       # D-36 (nota del 2026-11-26)
M_FAMILY = 3                       # famiglia confermativa {Conv-AE, LSTM-AE, previsione} contro pca
LEVEL = 1 - ALPHA / M_FAMILY
DELTA = 0.05                       # D-30
N_BOOT = 10_000                    # minimo di D-36 per kind: official
R_MAIN = 10_000                    # repliche per forma a σ = 1
R_GRID = 1_000                     # repliche della griglia (forma principale)
SEED_DATA = 20261201
SEED_INDICES = 20261202
SIGMA_GRID = (0.02, 0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30)
SHAPES = ("normal", "t3", "hetero", "lognormal")
MAIN_SHAPE = "normal"
HETERO_RATIOS = {"1": 0.5, "2": 1.0, "3": 2.0}     # = scripts/sim_ci_methods.py SIGMA
T_DF = 3
LOGNORMAL_MEAN = math.exp(0.5)                      # lognormale(0, 1) centrata e a varianza 1 (sim_ci_methods.py)
LOGNORMAL_SD = math.sqrt((math.e - 1) * math.e)
SD_CI_LEVEL = 0.95
STATUSES = ("bootstrap_t", "degenerate", "error")


# ---------------------------------------------------------------- disegno
def eval_group_sizes(spec_groups: Mapping[str, Sequence[str]], dev_machines: Sequence[str]) -> Dict[str, int]:
    """Numerosità per gruppo delle macchine di valutazione = gruppi del dataset meno le dev (solo config)."""
    dev = set(dev_machines)
    unknown = dev - {m for ms in spec_groups.values() for m in ms}
    if unknown:
        raise ValueError(f"macchine dev fuori dai gruppi del dataset: {sorted(unknown)}")
    return {str(g): sum(1 for m in ms if m not in dev) for g, ms in sorted(spec_groups.items())}


def synthetic_groups(sizes: Mapping[str, int]) -> Dict[str, str]:
    """Macchine fittizie per gruppo (nomi ordinati come l'ordine canonico di ``bootstrap.canonical_order``)."""
    return {f"g{g}_{i:02d}": str(g) for g, n in sizes.items() for i in range(int(n))}


def hetero_scales(sizes: Mapping[str, int], ratios: Mapping[str, float] = HETERO_RATIOS) -> Dict[str, float]:
    """σₕ/σ per la forma eteroschedastica: rapporti dati, riscalati a deviazione combinata (pesi nₕ − 1) uguale a 1."""
    num = sum((sizes[g] - 1) * ratios[g] ** 2 for g in sizes)
    den = sum(sizes[g] - 1 for g in sizes)
    pooled = math.sqrt(num / den)
    return {g: ratios[g] / pooled for g in sizes}


def unit_noise(shape: str, rng: np.random.Generator, n: int) -> np.ndarray:
    """Rumore a media 0 e varianza 1 (``hetero`` usa il normale; la scala per gruppo è in ``standardized``)."""
    if shape in ("normal", "hetero"):
        return rng.standard_normal(n)
    if shape == "t3":
        return rng.standard_t(T_DF, size=n) / math.sqrt(T_DF / (T_DF - 2))
    if shape == "lognormal":
        return (rng.lognormal(0.0, 1.0, size=n) - LOGNORMAL_MEAN) / LOGNORMAL_SD
    raise ValueError(f"forma sconosciuta: {shape!r}")


def standardized(shape: str, sizes: Mapping[str, int], r: int, seed: int) -> np.ndarray:
    """Matrice (r, n) di Δ a σ = 1 nell'ordine canonico; stesso flusso per forma, qualunque σ (linearità)."""
    groups = synthetic_groups(sizes)
    order = bs.canonical_order(groups)
    g = np.array([groups[m] for m in order])
    rng = np.random.default_rng([seed, SHAPES.index(shape)])
    z = np.stack([unit_noise(shape, rng, len(order)) for _ in range(int(r))]) if r else np.empty((0, len(order)))
    if shape == "hetero":
        sc = hetero_scales(sizes)
        z = z * np.array([sc[h] for h in g])
    return z


# ---------------------------------------------------------------- IC
def interval(d: np.ndarray, groups: Mapping[str, str], indices: np.ndarray, level: float = LEVEL) -> Dict[str, Any]:
    """Una replica con ``bootstrap_t_interval`` (D-76) senza modifiche; ``BootstrapError`` → stato ``error``."""
    order = bs.canonical_order(groups)
    try:
        r = bs.bootstrap_t_interval(dict(zip(order, map(float, d))), groups, indices, level)
    except bs.BootstrapError as exc:
        return {"status": "error", "theta_hat": float(np.mean(d)), "lower": np.nan, "upper": np.nan, "h": np.nan,
                "d_lower": np.nan, "d_upper": np.nan, "error": str(exc)}
    lo, hi, th = float(r["lower"]), float(r["upper"]), float(r["theta_hat"])
    return {"status": r["ci_status"], "theta_hat": th, "lower": lo, "upper": hi, "h": (hi - lo) / 2,
            "d_lower": th - lo, "d_upper": hi - th, "error": ""}


def replicate(shape: str, sigma: float, z: np.ndarray, groups: Mapping[str, str], indices: np.ndarray,
              level: float = LEVEL) -> pd.DataFrame:
    """Una riga per replica: Δ = σ·z, IC di ``interval``."""
    rows = [{"shape": shape, "sigma": float(sigma), "rep": i, **interval(sigma * zi, groups, indices, level)}
            for i, zi in enumerate(z)]
    return pd.DataFrame(rows)


def summarize(rep: pd.DataFrame, delta: float = DELTA) -> pd.DataFrame:
    """Riepilogo per (forma, σ): conteggi per stato; statistiche di h sulle repliche con IC (bootstrap_t e
    degenerate, h = 0); le repliche ``error`` non hanno IC e si contano soltanto."""
    out = []
    for (shape, sigma), g in rep.groupby(["shape", "sigma"], sort=False):
        ok = g[g["status"] != "error"]
        h = ok["h"].to_numpy(float)
        n_ok = int(h.size)
        row = {"shape": shape, "sigma": sigma, "n_rep": int(len(g)),
               **{f"n_{s}": int((g["status"] == s).sum()) for s in STATUSES}, "n_with_ci": n_ok}
        if n_ok:
            sd = float(h.std(ddof=1)) if n_ok > 1 else float("nan")
            row.update({"mean_h": float(h.mean()), "sd_h": sd, "q05_h": float(np.percentile(h, 5)),
                        "q50_h": float(np.percentile(h, 50)), "q95_h": float(np.percentile(h, 95)),
                        "mean_d_lower": float(ok["d_lower"].mean()), "mean_d_upper": float(ok["d_upper"].mean()),
                        "mc_se_mean_h": sd / math.sqrt(n_ok) if n_ok > 1 else float("nan"),
                        "mean_h_over_delta": float(h.mean()) / delta})
        hb = g.loc[g["status"] == "bootstrap_t", "h"].to_numpy(float)       # versione senza le degenerate
        row["mean_h_excl_degenerate"] = float(hb.mean()) if hb.size else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def kappa(summary_unit: pd.DataFrame, delta: float = DELTA) -> Dict[str, Dict[str, float]]:
    """Per forma, dal riepilogo a σ = 1: κ = E[h]/σ, σ* = δ/κ (e con la mediana di h)."""
    out = {}
    for _, r in summary_unit.iterrows():
        if float(r["sigma"]) != 1.0:
            raise ValueError("kappa vuole il riepilogo a σ = 1")
        k, k50, kx = float(r["mean_h"]), float(r["q50_h"]), float(r["mean_h_excl_degenerate"])
        out[str(r["shape"])] = {"kappa_mean": k, "kappa_median": k50, "sigma_star_mean": delta / k,
                                "sigma_star_median": delta / k50, "mc_se_kappa": float(r["mc_se_mean_h"]),
                                "kappa_mean_excl_degenerate": kx,
                                "sigma_star_mean_excl_degenerate": delta / kx if kx > 0 else float("nan"),
                                "n_degenerate": int(r["n_degenerate"]), "n_error": int(r["n_error"])}
    return out


def linearity_error(grid_rep: pd.DataFrame, unit_rep: pd.DataFrame) -> float:
    """Massimo scarto relativo |h(σ) − σ·h(1)| / (σ·h(1)) sulle stesse repliche (stessi valori standardizzati)."""
    base = unit_rep.set_index("rep")["h"]
    worst = 0.0
    for sigma, g in grid_rep.groupby("sigma"):
        ref = sigma * base.loc[g["rep"]].to_numpy(float)
        h = g["h"].to_numpy(float)
        m = np.isfinite(ref) & np.isfinite(h) & (ref != 0)
        if m.any():
            worst = max(worst, float(np.max(np.abs(h[m] - ref[m]) / np.abs(ref[m]))))
    return worst


# ---------------------------------------------------------------- σ delle dev
def sd_summary(deltas: Mapping[str, float], groups: Mapping[str, str], level: float = SD_CI_LEVEL) -> Dict[str, Any]:
    """Deviazione standard totale (ddof = 1) e combinata dentro i gruppi (pesi nₕ − 1), con IC da χ²."""
    machines = sorted(deltas)
    d = np.array([deltas[m] for m in machines], dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("Δ non finiti tra le macchine dev")
    g = np.array([groups[m] for m in machines])
    df_tot = d.size - 1
    ss_w = sum(float(((d[g == h] - d[g == h].mean()) ** 2).sum()) for h in sorted(set(g)))
    df_w = d.size - len(set(g))
    out = {"n_machines": int(d.size), "sd_total": float(d.std(ddof=1)), "df_total": df_tot,
           "sd_within": math.sqrt(ss_w / df_w) if df_w > 0 else float("nan"), "df_within": df_w}
    a = (1 - level) / 2
    for key, df in (("total", df_tot), ("within", df_w)):
        s = out[f"sd_{key}"]
        lo_f = math.sqrt(df / _st.chi2.ppf(1 - a, df)) if df > 0 else float("nan")
        hi_f = math.sqrt(df / _st.chi2.ppf(a, df)) if df > 0 else float("nan")
        out[f"sd_{key}_ci_lower"], out[f"sd_{key}_ci_upper"] = s * lo_f, s * hi_f
    return out


def dev_sd_table(dl_machines: pd.DataFrame, groups: Mapping[str, str], metric: str = "ap_norm") -> pd.DataFrame:
    """Da ``split_compare.dl_vs_pca`` (Δ per macchina): una riga per (coppia, split) con ``sd_summary``."""
    rows = []
    sub = dl_machines[dl_machines["metric"] == metric]
    cols = [c for c in sub.columns if c.startswith("delta_")]
    for model, g in sub.groupby("model", sort=True):
        for col in cols:
            deltas = dict(zip(g["machine"], g[col].astype(float)))
            rows.append({"metric": metric, "pair": f"{model} - {g['reference'].iloc[0]}",
                         "split": col[len("delta_"):], **sd_summary(deltas, groups)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- esecuzione completa
def run(sizes: Mapping[str, int], *, r_main: int = R_MAIN, r_grid: int = R_GRID, n_boot: int = N_BOOT,
        seed_data: int = SEED_DATA, seed_indices: int = SEED_INDICES, shapes: Sequence[str] = SHAPES,
        sigma_grid: Sequence[float] = SIGMA_GRID, level: float = LEVEL, delta: float = DELTA
        ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Repliche (tutte le righe), riepilogo per (forma, σ) e κ / σ* con la verifica della linearità."""
    if r_grid > r_main:
        raise ValueError("r_grid non può superare r_main (la griglia riusa le prime repliche)")
    groups = synthetic_groups(sizes)
    indices = bs.resample_indices(groups, n_boot, seed_indices)
    unit, grid = [], []
    for shape in shapes:
        z = standardized(shape, sizes, r_main, seed_data)
        u = replicate(shape, 1.0, z, groups, indices, level)
        unit.append(u)
        if shape == MAIN_SHAPE:
            for s in sigma_grid:
                grid.append(replicate(shape, s, z[:r_grid], groups, indices, level))
    unit_df = pd.concat(unit, ignore_index=True)
    grid_df = pd.concat(grid, ignore_index=True) if grid else unit_df.iloc[0:0]
    reps = pd.concat([unit_df, grid_df], ignore_index=True)
    summ = summarize(reps, delta)
    info = {"kappa": kappa(summarize(unit_df, delta), delta),
            "linearity_max_rel_error": (linearity_error(grid_df, unit_df[unit_df["shape"] == MAIN_SHAPE])
                                        if len(grid_df) else None),
            "design": {"group_sizes": dict(sizes), "level": level, "alpha": ALPHA, "m": M_FAMILY, "delta": delta,
                       "n_boot": int(n_boot), "r_main": int(r_main), "r_grid": int(r_grid),
                       "seed_data": int(seed_data), "seed_indices": int(seed_indices), "shapes": list(shapes),
                       "main_shape": MAIN_SHAPE, "sigma_grid": list(sigma_grid),
                       "hetero_ratios": dict(HETERO_RATIOS), "hetero_scales": hetero_scales(sizes)}}
    return reps, summ, info


def declarations(delta: float = DELTA) -> List[str]:
    return [
        "Analisi di pianificazione, solo descrittiva: nessun risultato di RQ2, nessuna probabilità degli esiti, "
        "nessun uso delle medie dei Δ delle dev.",
        f"L'esito non può cambiare δ, α, m o il metodo di RQ2; se E[h] supera δ = {delta}, si dichiara come limite "
        "di precisione prima dei run ufficiali.",
        "«Equivalente» richiede IC ⊂ [−δ, δ]: h ≤ δ è necessario, non sufficiente (proprietà della regola).",
        "h non dipende dalla media dei Δ né dagli effetti di gruppo (bootstrap e varianze dentro gli strati) e scala "
        "esattamente con σ = deviazione standard dentro i gruppi (pesi nₕ − 1).",
        "σ delle dev: 6 macchine (2 per gruppo; due già osservate, D-52), deviazione dentro i gruppi con 3 gradi di "
        "libertà; selezione fatta sul 60/20/20; in F11 Δ medi su 5 seed invece di 3.",
        "Repliche 'degenerate' nei riepiloghi con h = 0 (IC restituito da bootstrap_t_interval); repliche 'error' "
        "senza IC, contate e riportate.",
    ]
