"""
Piani ufficiali di F10 (passo 8c): ``configs/analysis/official.yaml`` (piano di analisi, D-42; uno solo per
``official`` e ``official_tau0``) e ``configs/stats/official.yaml`` (piano statistico, D-42, D-78), generati da
``scripts/make_official_plans.py``.

Criterio L1 del passo 7: nessun valore scritto a mano. Ogni valore viene da un file di configurazione verificato o da
una costante di questo modulo con il suo ID di decisione, controllata da ``tests/test_f10_official_plans.py``:
  * modelli, ``config_id`` e ruoli: config ufficiali risolte (``frozen.load_experiment``, stessa radice degli stadi
    official), verificate uguali all'uscita del generatore del passo 7 (``src/tuning/official.py``) dagli stessi
    ``selected.yaml``, ``grid.yaml``, ``tuning.yaml``, ``base.yaml`` e ``dev_machines.yaml``; ruoli dallo schema
    (``untrained_of``) e dalle costanti D-36, D-37, D-42;
  * terne di scoring (c0): ``selected.yaml`` tramite ``split_variant.load_selected`` (griglia e piano di tuning
    verificati);
  * griglia di scoring del piano di analisi: ``configs/analysis/tuning.yaml``, con gli ordini di spareggio di
    ``grid.yaml`` che ne coprono esattamente i livelli (``selection.check_tie_break_covers_plan``);
  * appartenenza ai blocchi: attributi delle classi (``native_only``, ``residual_aggs``, ``allowed_ts_aggs``, tramite
    ``src/stats/plan.py``), mai i nomi dei modelli (D-42 (f));
  * soglie del piano statistico: lette dal piano di analisi generato (livelli e ``n_past`` in un solo punto);
  * ``config_sha256`` e ``plan_sha256`` degli ``inputs``: calcolati dalle config risolte e dal piano di analisi
    generato (D-73 P6).

Sola lettura di file di configurazione: mai ``dataset/``, ``store*/``, ``results/`` (test). Il registro dei file
congelati non si tocca (passo 9).
"""

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import yaml

from src.stats import plan as sp
from src.tuning import grid as tg
from src.tuning import official as off
from src.tuning import selection as sel
from src.tuning import split_variant as sv
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from src.utils.schema import ConfigError

_ROOT = Path(__file__).resolve().parents[2]

# percorsi relativi alla radice del repository
ANALYSIS_REL = "configs/analysis/official.yaml"
STATS_REL = "configs/stats/official.yaml"
SELECTED_REL = "configs/tuning/selected.yaml"
GRID_REL = "configs/tuning/grid.yaml"
TUNING_PLAN_REL = "configs/analysis/tuning.yaml"
BASE_REL = "configs/base.yaml"
DEV_REL = "configs/dev_machines.yaml"
EXPERIMENTS_REL = "configs/experiments/official"
EXPERIMENTS = {name: f for f, (name, _) in off.EXPERIMENTS.items()}     # nome → file; ordine (primario, τ = 0)
PRIMARY = next(name for name, tau in off.EXPERIMENTS.values() if tau is None)

# ---------------------------------------------------------------- piano di analisi (D-42)
SCENARIOS = ("primary", "test_context")              # D-42 (d); D-20, D-32, D-60
TS_AGGS = ("last", "mean", "max")                    # D-42 (d)
STATIC_LEVELS = (98.0, 99.0, 99.5)                   # D-42 (b)
CANONICAL_STATIC = 98.0                              # D-42 (b): soglia statica canonica, storica (D-50)
ROLLING_LEVELS = (99.0, 99.5)                        # D-42 (c)
N_PAST = (720, 1440)                                 # D-42 (c); 2880 escluso (nota del 2026-11-10)
ORACLE = True                                        # D-42 (d)
PA = ("static_pct", "oracle")                        # D-42 (d): RQ1b e RQ4 hanno pa falso per definizione (D-73)

# ---------------------------------------------------------------- piano statistico
STATS_NAME = "official_stats"                        # D-78 (non official: nota del 2026-12-04 su D-73)
ETA2_PRINCIPAL = "without_machine"                   # D-42 (e), RQ1a, RQ1b, RQ4
# D-42 (f): modelli confrontati
COMPARED = ("pca", "conv_autoencoder", "lstm_autoencoder", "lstm_forecaster", "rolling_zscore", "input_norm")
REFERENCE = "pca"                                    # D-37: PCA a finestre, riferimento di RQ2 e dei blocchi
POINTWISE_BASELINE = "pca_pointwise"                 # D-37, nota del 2026-12-02: baseline descrittiva
FAMILY = ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster")   # D-36 (nota del 2026-11-26): m = 3
RQ1A_METRICS = (("free", "ap_norm"), ("free", "roc_auc"), ("free", "vus_pr"), ("thr", "f1"))     # D-42 (f)
RQ1B_METRICS = (("free", "ap_norm"), ("thr", "f1"))                                              # D-42 (f)
RQ4_METRICS = ("f1",)                                                                            # D-07, D-42 (f)
RQ4_DESCRIPTIVE = ("fpr", "precision", "recall", "false_alarms_per_1440", "event_recall", "detection_delay")  # D-42
RQ4_OFFSET_INDICATOR = True                          # D-42 (f)
RQ2_METRIC = sp.OFFICIAL_RQ2_METRIC                  # D-07
DELTA = 0.05                                         # D-30
DELTA_SENSITIVITY = (0.02, 0.10)                     # D-30, D-78
ALPHA = 0.05                                         # D-36 (nota del 2026-11-26)
CI_METHOD = "stratified_bootstrap_t"                 # D-76
N_BOOT = 10_000                                      # D-78 (minimo di D-36)
BOOT_SEED = 20261209                                 # D-78
SIGN_FLIP = True                                     # D-36, D-78
RANDOM_BASELINE = True                               # D-78
MIN_MACHINES_PER_GROUP = 5                           # D-76, D-78 (RQ2 e RQ3)
RQ3_DESCRIPTORS = ("prevalence", "n_events", "q_out", "d_eff")   # D-43
RQ3_ALPHA = 0.05                                     # D-78
RQ3_STATISTIC = "within_group"                       # D-73 (nota del passo 9), D-78
RQ3_CI = "fisher_bonett_wright"                      # D-73 (nota del passo 9), D-78
DESCRIPTIVE_FREE = ("ap_norm", "roc_auc", "vus_pr", "ap")        # D-78: free, primary, last
DESCRIPTIVE_THR = ("f1", "event_recall", "detection_delay")     # D-78: thr, soglia statica canonica
CONCORDANCE_METRICS = ("ap_norm", "roc_auc", "vus_pr", "f1")    # D-78
EXCLUSIONS = {                                                   # D-44 (forma di D-73 P8)
    "failed_fit": "exclude_fit",
    "nonfinite_loss": "exclude_fit",
    "nonfinite_cal": "exclude_fit",
    "nonfinite_test": "keep",
    "nan_rows": {
        "nonfinite_residual_cal": "exclude_fit",
        "nonfinite_residual_test": "exclude_fit",
        "nonfinite_residual_test_ctx_head": "exclude_machine_pair",
        "region_without_both_classes": "exclude_machine_pair",
        "projection_nan_cal": "error",
        "projection_nan_test": "error",
        "nonfinite_score": "error",
    },
    "min_events": {"n": 1, "action": "exclude_machine_pair"},
    "exclude_fit_sensitivity": True,
}


@dataclass(frozen=True)
class Sources:
    """Ingressi verificati del generatore (solo file di configurazione)."""
    selected: sv.Selected
    tuning_plan: ap.AnalysisPlan
    grid: tg.Grid
    configs: Mapping[str, Any]               # nome dell'esperimento → config risolta, ordine di EXPERIMENTS
    shas: Mapping[str, str]                  # percorso relativo → sha256 del testo LF


def load_sources(root: Union[str, Path] = _ROOT) -> Sources:
    """Legge e verifica gli ingressi (``ConfigError`` se incoerenti)."""
    root = Path(root)
    p = {rel: root / rel for rel in (SELECTED_REL, GRID_REL, TUNING_PLAN_REL, BASE_REL, DEV_REL)}
    grid = tg.load_grid(p[GRID_REL])
    tuning = ap.load_analysis_plan(p[TUNING_PLAN_REL])
    problems = sel.check_tie_break_covers_plan(grid, tuning)
    if problems:
        raise ConfigError(f"{TUNING_PLAN_REL} incoerente con {GRID_REL}: " + "; ".join(problems))
    selected = sv.load_selected(p[SELECTED_REL], p[GRID_REL], p[BASE_REL], p[TUNING_PLAN_REL])
    expected = off.generate(p[SELECTED_REL], p[GRID_REL], p[BASE_REL], p[DEV_REL], p[TUNING_PLAN_REL])
    configs, shas = {}, {rel: sv.text_sha256(path) for rel, path in p.items() if rel != BASE_REL}
    for name, f in EXPERIMENTS.items():
        path = root / EXPERIMENTS_REL / f
        if not path.is_file() or path.read_text(encoding="utf-8") != expected[f]:
            raise ConfigError(f"{EXPERIMENTS_REL}/{f} diverso dall'uscita di scripts/make_official_experiments.py con "
                              "gli stessi selected.yaml, grid.yaml, tuning.yaml, base.yaml e dev_machines.yaml "
                              "(rigenerarlo prima dei piani)")
        cfg = frozen.load_experiment(root, path)
        if cfg.name != name or cfg.kind != off.KIND:
            raise ConfigError(f"{EXPERIMENTS_REL}/{f}: atteso experiment {name!r} kind {off.KIND!r}")
        configs[name] = cfg
        shas[f"{EXPERIMENTS_REL}/{f}"] = sv.text_sha256(path)
    first, *rest = configs.values()
    for c in rest:
        if c.run_models != first.run_models or any(cfgmod.config_id(c.models[m]) != cfgmod.config_id(first.models[m])
                                                    for m in first.run_models):
            raise ConfigError(f"{c.name}: modelli o config_id diversi da {first.name} (D-73 P6 (ii))")
    return Sources(selected=selected, tuning_plan=tuning, grid=grid, configs=configs, shas=shas)


# ---------------------------------------------------------------- piano di analisi
def build_analysis_plan(src: Sources, n_past: Sequence[int] = N_PAST) -> Dict[str, Any]:
    """Piano di analisi (D-42 (a)–(d)); ``n_past`` modificabile solo per le prove sintetiche (passo 8d)."""
    wta_order = src.grid.tie_break["window_time_aggs"]
    rolling = [{"level": lv, "n_past": n} for n in n_past for lv in ROLLING_LEVELS]
    plan = {
        "scenarios": list(SCENARIOS),
        "window_time_aggs": [w for w in wta_order if w in src.tuning_plan.window_time_aggs],
        "scorings": [{"sensor_agg": s, "normalizer": n} for s, n in src.grid.tie_break["scorings"]],
        "ts_aggs": list(TS_AGGS),
        "thresholds": {"static_pct": list(STATIC_LEVELS), "roll_quantile": copy.deepcopy(rolling),
                       "roll_robust_z": copy.deepcopy(rolling), "oracle": ORACLE},
        "pa": list(PA),
    }
    validated = ap.validate_plan(copy.deepcopy(plan))
    for cfg in src.configs.values():
        ap.check_plan_for_experiment(validated, cfg)
    return plan


# ---------------------------------------------------------------- piano statistico
def _roles(cfg) -> Tuple[List[str], List[str]]:
    """(modelli confrontati, baseline descrittive) nell'ordine di ``run_models``."""
    models = list(cfg.run_models)
    baselines = [m for m in models if sp.is_untrained(m) or m == POINTWISE_BASELINE]
    compared = [m for m in models if m not in baselines]
    if sorted(compared) != sorted(COMPARED):
        raise ConfigError(f"modelli confrontati {compared} diversi da quelli di D-42 (f) {list(COMPARED)}")
    if REFERENCE not in compared or not set(FAMILY) <= set(compared):
        raise ConfigError(f"riferimento {REFERENCE!r} (D-37) o famiglia {list(FAMILY)} (D-36) fuori dai confrontati")
    return compared, baselines


def _ordered(levels: Sequence[str], order: Sequence[str]) -> List[str]:
    return [x for x in order if x in levels]


def build_stats_plan(src: Sources, analysis: Mapping[str, Any]) -> Dict[str, Any]:
    """Piano statistico (D-42 (e)–(g), D-78, D-44), coerente con il piano di analisi dato."""
    aplan = ap.validate_plan(copy.deepcopy(dict(analysis)))
    psha = ap.plan_sha256(aplan)
    cfg = src.configs[PRIMARY]
    cid = {m: cfgmod.config_id(cfg.models[m]) for m in cfg.run_models}
    compared, baselines = _roles(cfg)

    def scored(m: str) -> Dict[str, str]:
        return {"model": m, "config_id": cid[m], **dict(zip(sp.SCORING_KEYS, src.selected.scoring(m)))}

    def ref(m: str) -> Dict[str, str]:
        return {"model": m, "config_id": cid[m]}

    if CANONICAL_STATIC not in aplan.static_pct:
        raise ConfigError(f"soglia statica canonica {CANONICAL_STATIC} assente dal piano di analisi (D-42 (b))")
    static = {"policy": sp.STATIC, "level": CANONICAL_STATIC}
    design = ([{"policy": sp.STATIC, "level": lv} for lv in aplan.static_pct]
              + [{"policy": pol, "level": lv, "n_past": n} for pol in sp.ROLLING for lv, n in getattr(aplan, pol)])
    c0 = {k: sp.FIXED["rq2"][k] for k in ("ts_agg", "scenario")}          # D-42 (g)

    # RQ1a: blocco A con tutti i ts_agg (modelli che li ammettono tutti), blocco B con i ts_agg comuni (D-42 (f), D-74)
    scen = _ordered(aplan.scenarios, SCENARIOS)
    all_ts = _ordered(aplan.ts_aggs, TS_AGGS)
    a_models = [m for m in compared if set(all_ts) <= set(sp.model_ts_aggs(m))]
    common_ts = [t for t in all_ts if all(t in sp.model_ts_aggs(m) for m in compared)]
    if a_models == compared or c0["ts_agg"] not in common_ts:
        raise ConfigError(f"RQ1a: regola dei blocchi A e B di D-42 (f) non applicabile (modelli di A {a_models}, "
                          f"ts_agg comuni {common_ts})")
    rq1a_blocks = []
    for g, ms, tsl in (("a", a_models, all_ts), ("b", compared, common_ts)):
        for table, metric in RQ1A_METRICS:
            factors: Dict[str, Any] = {"ts_agg": list(tsl), "scenario": list(scen)}
            tau: Dict[str, Any] = dict(c0)
            if table == "thr":
                factors.update(threshold=[dict(static), {"policy": sp.ORACLE}], pa=[False, True])
                tau.update(threshold=dict(static), pa=False)
            rq1a_blocks.append({"name": f"{g}_{metric}", "table": table, "metric": metric,
                                "models": [scored(m) for m in ms], "factors": factors, "tau_reference": tau,
                                "delta_reference": scored(REFERENCE)})

    # RQ1b: B1 modelli con tutti i window_time_agg, B2 con quelli comuni, N i modelli native (D-42 (f), D-25, D-74)
    wtas = _ordered(aplan.window_time_aggs, sp.RESIDUAL_WTA)
    natives = [m for m in compared if sp.is_native(m)]
    residual = [m for m in compared if not sp.is_native(m)]
    b1 = [m for m in residual if set(wtas) <= set(sp.model_window_time_aggs(m))]
    common_wta = [w for w in wtas if all(w in sp.model_window_time_aggs(m) for m in residual)]
    if b1 == residual or not common_wta or len(natives) != 1 or REFERENCE not in b1:
        raise ConfigError(f"RQ1b: regola dei blocchi B1, B2 e N di D-42 (f) non applicabile (B1 {b1}, window_time_agg "
                          f"comuni {common_wta}, native {natives})")
    preproc = list(src.configs)

    def terne(ws: Sequence[str]) -> List[Dict[str, str]]:
        return [{"window_time_agg": w, "sensor_agg": s, "normalizer": n} for w in ws for s, n in
                [(e["sensor_agg"], e["normalizer"]) for e in analysis["scorings"]]]
    rq1b_blocks = []
    for g, ms, ws in (("b1", b1, wtas), ("b2", residual, common_wta), ("n", natives, None)):
        for table, metric in RQ1B_METRICS:
            factors = {} if ws is None else {"scoring": terne(ws)}
            if table == "thr":
                factors["threshold"] = copy.deepcopy(design)
            factors["preproc"] = list(preproc)
            if ws is None:
                tau, delta = None, None                                    # un solo modello (D-42 (f))
            else:
                tau = {"scoring": [scored(m) for m in ms]}                 # c0 = mappa di selected.yaml (opzione B)
                if table == "thr":
                    tau["threshold"] = dict(static)
                tau["preproc"] = PRIMARY
                delta = ref(REFERENCE)
            rq1b_blocks.append({"name": f"{g}_{metric}", "table": table, "metric": metric,
                                "models": [ref(m) for m in ms], "factors": factors, "tau_reference": tau,
                                "delta_reference": delta})

    plan = {
        "stats": {"name": STATS_NAME, "kind": off.KIND, "machine_role": "eval"},
        "inputs": [{"experiment": n, "config_sha256": cfgmod.config_sha256(c), "plan_sha256": psha}
                   for n, c in src.configs.items()],
        "primary_experiment": PRIMARY,
        "exclusions": copy.deepcopy(EXCLUSIONS),
        "descriptive": ([{"table": "free", "metric": m, "scenario": c0["scenario"], "ts_agg": c0["ts_agg"],
                          "threshold": None} for m in DESCRIPTIVE_FREE]
                        + [{"table": "thr", "metric": m, "scenario": c0["scenario"], "ts_agg": c0["ts_agg"],
                            "threshold": dict(static)} for m in DESCRIPTIVE_THR]),
        "descriptive_baselines": [ref(m) for m in baselines],
        "rq2": {"metric": RQ2_METRIC, "reference": scored(REFERENCE), "family": [scored(m) for m in FAMILY],
                "delta": DELTA, "delta_sensitivity": list(DELTA_SENSITIVITY), "alpha": ALPHA,
                "ci": {"method": CI_METHOD, "n_boot": N_BOOT, "seed": BOOT_SEED}, "sign_flip": SIGN_FLIP,
                "min_machines_per_group": MIN_MACHINES_PER_GROUP, "baselines": [scored(m) for m in baselines],
                "random_baseline": RANDOM_BASELINE},
        "rq1a": {"eta2_principal": ETA2_PRINCIPAL,
                 "metric_concordance": {"metrics": list(CONCORDANCE_METRICS), "threshold": dict(static),
                                        "models": [scored(m) for m in compared], "reference": scored(REFERENCE)},
                 "blocks": rq1a_blocks},
        "rq1b": {"eta2_principal": ETA2_PRINCIPAL, "blocks": rq1b_blocks},
        "rq3": {"descriptors": list(RQ3_DESCRIPTORS), "alpha": RQ3_ALPHA, "statistic": RQ3_STATISTIC,
                "ci": {"method": RQ3_CI}, "min_machines_per_group": MIN_MACHINES_PER_GROUP},
        "rq4": {"eta2_principal": ETA2_PRINCIPAL, "metrics": list(RQ4_METRICS),
                "descriptive_metrics": list(RQ4_DESCRIPTIVE), "models": [scored(m) for m in compared],
                "thresholds": copy.deepcopy(design), "offset_indicator": RQ4_OFFSET_INDICATOR},
    }
    sp.validate_stats_plan(copy.deepcopy(plan))
    return plan


def build_plans(src: Sources, n_past: Sequence[int] = N_PAST) -> Dict[str, Dict[str, Any]]:
    """{"analysis": piano di analisi, "stats": piano statistico}."""
    analysis = build_analysis_plan(src, n_past)
    return {"analysis": analysis, "stats": build_stats_plan(src, analysis)}


# ---------------------------------------------------------------- testo
def _dump(data: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(data), sort_keys=False, default_flow_style=None, allow_unicode=True, width=120)


def _sources_lines(src: Sources, rels: Sequence[str]) -> List[str]:
    return [f"#   {rel}  {src.shas[rel]}" for rel in rels]


def render_analysis(src: Sources, plan: Mapping[str, Any]) -> str:
    head = [
        "# GENERATO da scripts/make_official_plans.py (F10 passo 8c): non modificare a mano, si rigenera.",
        "# Piano di analisi UFFICIALE (D-42; D-72 C8), uno solo per official e official_tau0 (D-42 (d)). Bozza fino al",
        "# congelamento (passo 9 di F10, registro configs/frozen/registry.yaml).",
        "# Fonti (sha256 del testo LF):",
        *_sources_lines(src, (TUNING_PLAN_REL, GRID_REL, SELECTED_REL)),
        "#   griglia di scoring = coppie di tuning.yaml (D-41) x window_time_aggs, ordine di grid.yaml (tie_break);",
        "#   contiene le terne selezionate di selected.yaml (test, L2).",
        "# Costanti del generatore (src/tuning/official_plans.py):",
        f"#   scenarios {list(SCENARIOS)}, ts_aggs {list(TS_AGGS)} (D-42 (d))",
        f"#   oracle {str(ORACLE).lower()}, pa {list(PA)} (D-42 (d))",
        f"#   static_pct {list(STATIC_LEVELS)}, canonica {CANONICAL_STATIC} (D-42 (b), D-50)",
        f"#   soglie mobili: livelli {list(ROLLING_LEVELS)} x n_past {list(N_PAST)} per roll_quantile e roll_robust_z "
        "(D-42 (c))",
        "# Le soglie mobili si applicano solo con ts_agg last (D-24); nessun legacy_export (solo legacy2).",
    ]
    return "\n".join(head) + "\n" + _dump(plan)


def render_stats(src: Sources, plan: Mapping[str, Any]) -> str:
    exps = [f"{EXPERIMENTS_REL}/{f}" for f in EXPERIMENTS.values()]
    head = [
        "# GENERATO da scripts/make_official_plans.py (F10 passo 8c): non modificare a mano, si rigenera.",
        "# Piano statistico UFFICIALE (D-73 P5): si congela per ultimo (passo 9 di F10). Nome official_stats (D-78).",
        "# Fonti (sha256 del testo LF):",
        *_sources_lines(src, (SELECTED_REL, TUNING_PLAN_REL, GRID_REL, *exps)),
        f"#   inputs: config_sha256 delle config risolte e plan_sha256 di {ANALYSIS_REL} (D-73 P6)",
        "# Modelli, config_id e terne (c0): config ufficiali e selected.yaml; blocchi dagli attributi delle classi.",
        "# Costanti del generatore (src/tuning/official_plans.py):",
        f"#   riferimento {REFERENCE} (D-37); famiglia {list(FAMILY)}, alpha {ALPHA} (D-36)",
        f"#   baseline descrittive: {POINTWISE_BASELINE} (D-37) e AE non addestrati (D-69)",
        f"#   delta {DELTA} (D-30), sensibilità {list(DELTA_SENSITIVITY)} esplorativa (D-30, D-78)",
        f"#   bootstrap {CI_METHOD} (D-76), B {N_BOOT}, seed {BOOT_SEED} (D-78); min_machines_per_group "
        f"{MIN_MACHINES_PER_GROUP} (D-76)",
        f"#   rq3: descrittori {list(RQ3_DESCRIPTORS)} (D-43); alpha {RQ3_ALPHA}, {RQ3_STATISTIC}, {RQ3_CI} (D-78)",
        f"#   eta2 principale {ETA2_PRINCIPAL}; blocchi RQ1a A e B, RQ1b B1, B2 e N; RQ4 (D-42 (e)-(g))",
        f"#   concordanza tra metriche {list(CONCORDANCE_METRICS)} a c0 (D-78); descrittive (D-78); esclusioni (D-44)",
    ]
    return "\n".join(head) + "\n" + _dump(plan)


def generate(root: Union[str, Path] = _ROOT) -> Dict[str, str]:
    """{percorso relativo: testo} dei due piani ufficiali."""
    src = load_sources(root)
    plans = build_plans(src)
    return {ANALYSIS_REL: render_analysis(src, plans["analysis"]), STATS_REL: render_stats(src, plans["stats"])}
