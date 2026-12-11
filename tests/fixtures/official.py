"""
Ambiente sintetico per i run ``kind: official`` (F10 passo 6): repository git in ``tmp_path`` con la propria copia di
``configs/base.yaml`` e ``configs/models``, dati sintetici ignorati da git, due esperimenti official (``official`` e
``official_tau0``, differenti solo per ``min_range``), piano di analisi, piano statistico e registro dei file
congelati, tutto committato (albero pulito). Percorsi relativi a ``repo_root``: i test fanno ``chdir`` nel repository.

``base.yaml`` del repository sintetico differisce da quello del codice (``training.patience`` 11 invece di 10), così un
caricamento con la base sbagliata non passa i controlli: una sola radice (revisione di 6a).
"""

import copy
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import yaml

from src.stats import plan as sp
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from tests import test_f7_plan as tp
from tests.fixtures.datasets import SYNTH_DEV, SYNTH_EVAL, write_synth_dataset
from tests.fixtures.f5 import synth_spec
from tests.fixtures.code_freeze import add_code, code_block
from tests.fixtures.git_repo import git, make_repo

ROOT = Path(__file__).resolve().parents[2]
DEV, EVAL = SYNTH_DEV[0], SYNTH_EVAL[0]
EXP = {"official": "configs/experiments/official/official.yaml",
       "official_tau0": "configs/experiments/official/official_tau0.yaml"}
ANALYSIS = "configs/analysis/official.yaml"
STATS = "configs/stats/official.yaml"
PLAN = {"scenarios": ["primary"], "window_time_aggs": ["last"],
        "scorings": [{"sensor_agg": "mean", "normalizer": "std"}], "ts_aggs": ["last"],
        "thresholds": {"static_pct": [98.0], "roll_quantile": [], "roll_robust_z": [], "oracle": False},
        "pa": []}
UNTRAINED_CONV = {"channels": [16, 32], "latent_dim": 8, "score_batch_size": 64}
# Run completo (passo 6c, test 11): piano di analisi dell'ambiente di F7 (test_context richiede step 1, D-60)
FULL_PLAN = {"scenarios": ["primary", "test_context"], "window_time_aggs": ["last", "mean"],
             "scorings": [{"sensor_agg": "mean", "normalizer": "none"}, {"sensor_agg": "max", "normalizer": "std"}],
             "ts_aggs": ["last", "mean"],
             "thresholds": {"static_pct": [98.0], "roll_quantile": [{"level": 99.0, "n_past": 20}],
                            "roll_robust_z": [{"level": 95.0, "n_past": 20}], "oracle": True},
             "pa": ["static_pct", "oracle"]}
FULL_MODELS = ("pca", "input_norm")
STATIC = {"policy": "static_pct", "level": 98.0}
ROLLQ = {"policy": "roll_quantile", "level": 99.0, "n_past": 20}


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def experiment(name: str, min_range: float, *, run_models: Sequence[str] = ("input_norm",),
               machines: Sequence[str] = (EVAL,), data_dir: str = "synth/data", store_root: str = "store",
               step: Optional[int] = None) -> dict:
    """Specifica di un esperimento official sintetico (``split3``, seed 42), con percorsi relativi."""
    raw = synth_spec(data_dir, store_root, mode="split3", step=step, seeds=(42,), run_models=tuple(run_models))
    raw["experiment"] = {"name": name, "kind": "official", "seeds": [42]}
    raw["data"]["machines"] = list(machines)
    raw["preprocessing"]["min_range"] = min_range
    raw["models"]["conv_autoencoder"] = {"channels": [16, 32], "latent_dim": 8}
    raw["models"]["conv_autoencoder_untrained"] = dict(UNTRAINED_CONV)
    del raw["training"]                                   # da base.yaml di repo_root (patience 11)
    return raw


TRAINING = {"max_epochs": 1, "patience": 10, "min_delta": 1e-6, "learning_rate": 1e-3, "weight_decay": 1e-5,
            "batch_size": 64}


def as_mapping(raw: dict, kind: str = "official") -> dict:
    """Specifica completa da passare come mappa (senza ereditare da ``base.yaml``)."""
    out = copy.deepcopy(raw)
    out["experiment"]["kind"] = kind
    out["training"] = dict(TRAINING)
    return out


def config_hashes(root: Path) -> Dict[str, tuple]:
    plan_sha = ap.plan_sha256(ap.load_analysis_plan(root / ANALYSIS))
    return {n: (cfgmod.config_sha256(frozen.load_experiment(root, root / rel)), plan_sha) for n, rel in EXP.items()}


def stats_plan(registered: Dict[str, tuple]) -> dict:
    """Piano d'esempio di F7 in forma official, con gli esperimenti del repository sintetico."""
    text = json.dumps(tp._official()).replace(tp.EXP_P, "official").replace(tp.EXP_S, "official_tau0")
    plan = json.loads(text)
    plan["inputs"] = [{"experiment": n, "config_sha256": c, "plan_sha256": p} for n, (c, p) in registered.items()]
    return plan


def full_stats_plan(root: Path, registered: Dict[str, tuple]) -> dict:
    """Piano statistico official coerente con gli esperimenti del run completo (modelli ``FULL_MODELS``, livelli di
    ``FULL_PLAN``; struttura del piano di ``tests/test_f7_inputs.py::raw_plan``), con B = 10.000 (D-36)."""
    cfg = frozen.load_experiment(root, root / EXP["official"])

    def scored(m, w="last", s="mean", n="none"):
        return {"model": m, "config_id": cfgmod.config_id(cfg.models[m]), "window_time_agg": w, "sensor_agg": s,
                "normalizer": n}

    def ref(m):
        return {"model": m, "config_id": cfgmod.config_id(cfg.models[m])}
    pca, inorm = scored("pca"), scored("input_norm")
    return {
        "stats": {"name": "official_stats", "kind": "official", "machine_role": "eval"},
        "inputs": [{"experiment": n, "config_sha256": c, "plan_sha256": p} for n, (c, p) in registered.items()],
        "primary_experiment": "official",
        "exclusions": {"failed_fit": "exclude_machine_pair", "nonfinite_loss": "error",
                       "nonfinite_cal": "exclude_machine_pair", "nonfinite_test": "keep",
                       "nan_rows": {r: "exclude_machine_pair" for r in tp.ts.NAN_REASONS},
                       "min_events": {"n": 1, "action": "exclude_machine_pair"}, "exclude_fit_sensitivity": False},
        "descriptive": [{"table": "free", "metric": "ap_norm", "scenario": "primary", "ts_agg": "last",
                         "threshold": None}],
        "descriptive_baselines": [],
        "rq2": {"metric": "ap_norm", "reference": pca, "family": [inorm], "delta": 0.05,
                "delta_sensitivity": None, "alpha": 0.05,
                "ci": {"method": "stratified_bootstrap_t", "n_boot": 10_000, "seed": 1},
                "sign_flip": True, "min_machines_per_group": 5, "baselines": [], "random_baseline": False},
        "rq1a": {"eta2_principal": "without_machine", "metric_concordance": None, "blocks": [
            {"name": "measure", "table": "thr", "metric": "f1", "models": [pca, inorm],
             "factors": {"ts_agg": ["last", "mean"], "scenario": ["primary", "test_context"],
                         "threshold": [STATIC, {"policy": "oracle"}], "pa": [False, True]},
             "tau_reference": {"ts_agg": "last", "scenario": "primary", "threshold": STATIC, "pa": False},
             "delta_reference": pca}]},
        "rq1b": {"eta2_principal": "total", "blocks": [
            {"name": "design", "table": "thr", "metric": "f1", "models": [ref("pca"), ref("input_norm")],
             "factors": {"scoring": [{"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "none"},
                                     {"window_time_agg": "mean", "sensor_agg": "max", "normalizer": "std"}],
                         "threshold": [STATIC, ROLLQ], "preproc": ["official", "official_tau0"]},
             "tau_reference": {"scoring": {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "none"},
                               "threshold": STATIC, "preproc": "official"},
             "delta_reference": ref("pca")}]},
        "rq3": None,
        "rq4": {"eta2_principal": "without_machine", "metrics": ["f1", "fpr"], "descriptive_metrics": [],
                "models": [pca, inorm], "thresholds": [STATIC, ROLLQ], "offset_indicator": True},
    }


def registry(root: Path, complete: bool = True, reverse: bool = False) -> dict:
    items = list(config_hashes(root).items())
    return {"format": 2, "complete": complete, "code": code_block(root),
            "experiments": [{"name": n, "config": EXP[n], "config_sha256": c, "analysis_plan": ANALYSIS,
                             "plan_sha256": p} for n, (c, p) in (items[::-1] if reverse else items)],
            "stats_plan": {"path": STATS,
                           "stats_plan_sha256": sp.stats_plan_sha256(sp.load_stats_plan(root / STATS))}}


def freeze(root: Path, complete: bool = True, message: str = "congelamento", full: bool = False,
           reverse: bool = False) -> None:
    """Riscrive piano statistico e registro coerenti con i file presenti e committa tutto (albero pulito)."""
    h = config_hashes(root)
    write_yaml(root / STATS, full_stats_plan(root, h) if full else stats_plan(h))
    write_yaml(frozen.registry_path(root), registry(root, complete, reverse))
    commit(root, message)


def commit(root: Path, message: str) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)


def build_repo(root: Path, *, mutate: Optional[Callable[[dict], None]] = None,
               mutate_tau0: Optional[Callable[[dict], None]] = None, complete: bool = True,
               register: bool = True, nosplit: bool = False, full: bool = False, reverse: bool = False,
               **exp_kw) -> Dict[str, Path]:
    """Repository official sintetico. ``mutate`` modifica la specifica di ``official`` prima del congelamento (le
    protezioni si provano su config registrate: i controlli puri della config non dipendono dal registro);
    ``register=False`` = nessun registro; ``nosplit`` = dataset senza ``split_file`` (P-c); ``full`` = run completo
    (``FULL_MODELS``, ``FULL_PLAN``, step 1, piano statistico ``full_stats_plan``); ``reverse`` = esperimenti del
    registro in ordine inverso."""
    if full:
        exp_kw = dict({"run_models": FULL_MODELS, "step": 1}, **exp_kw)
    make_repo(root)
    add_code(root)                               # impronta del codice in HEAD prima del registro (passo 9a)
    with open(root / ".gitignore", "a", encoding="utf-8") as fh:
        fh.write("synth/\n")
    (root / "configs" / "models").mkdir(parents=True)
    base = cfgmod.load_yaml_strict(ROOT / "configs" / "base.yaml")
    base["training"]["patience"] = 11
    write_yaml(frozen.base_path(root), base)
    for f in (ROOT / "configs" / "models").glob("*.yaml"):
        shutil.copyfile(f, frozen.models_dir(root) / f.name)
    paths = write_synth_dataset(root / "synth", spec_overrides={"split_file": None} if nosplit else None)
    off = experiment("official", 0.02, **exp_kw)
    tau0 = experiment("official_tau0", 0.0, **exp_kw)
    if mutate is not None:
        mutate(off)
    if mutate_tau0 is not None:
        mutate_tau0(tau0)
    write_yaml(root / EXP["official"], off)
    write_yaml(root / EXP["official_tau0"], tau0)
    write_yaml(root / ANALYSIS, copy.deepcopy(FULL_PLAN if full else PLAN))
    if register:
        freeze(root, complete, full=full, reverse=reverse)
    else:
        write_yaml(root / STATS, stats_plan(config_hashes(root)))
        commit(root, "senza registro")
    return {"root": root, "datasets_dir": paths["spec"].parent, "exp": root / EXP["official"],
            "exp_tau0": root / EXP["official_tau0"], "plan": root / ANALYSIS, "stats": root / STATS}
