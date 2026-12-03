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


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def experiment(name: str, min_range: float, *, run_models: Sequence[str] = ("input_norm",),
               machines: Sequence[str] = (EVAL,), data_dir: str = "synth/data", store_root: str = "store") -> dict:
    """Specifica di un esperimento official sintetico (``split3``, seed 42), con percorsi relativi."""
    raw = synth_spec(data_dir, store_root, mode="split3", seeds=(42,), run_models=tuple(run_models))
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


def registry(root: Path, complete: bool = True) -> dict:
    return {"format": 1, "complete": complete,
            "experiments": [{"name": n, "config": EXP[n], "config_sha256": c, "analysis_plan": ANALYSIS,
                             "plan_sha256": p} for n, (c, p) in config_hashes(root).items()],
            "stats_plan": {"path": STATS,
                           "stats_plan_sha256": sp.stats_plan_sha256(sp.load_stats_plan(root / STATS))}}


def freeze(root: Path, complete: bool = True, message: str = "congelamento") -> None:
    """Riscrive piano statistico e registro coerenti con i file presenti e committa tutto (albero pulito)."""
    write_yaml(root / STATS, stats_plan(config_hashes(root)))
    write_yaml(frozen.registry_path(root), registry(root, complete))
    commit(root, message)


def commit(root: Path, message: str) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)


def build_repo(root: Path, *, mutate: Optional[Callable[[dict], None]] = None,
               mutate_tau0: Optional[Callable[[dict], None]] = None, complete: bool = True,
               register: bool = True, nosplit: bool = False, **exp_kw) -> Dict[str, Path]:
    """Repository official sintetico. ``mutate`` modifica la specifica di ``official`` prima del congelamento (le
    protezioni si provano su config registrate: i controlli puri della config non dipendono dal registro);
    ``register=False`` = nessun registro; ``nosplit`` = dataset senza ``split_file`` (P-c)."""
    make_repo(root)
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
    write_yaml(root / ANALYSIS, copy.deepcopy(PLAN))
    if register:
        freeze(root, complete)
    else:
        write_yaml(root / STATS, stats_plan(config_hashes(root)))
        commit(root, "senza registro")
    return {"root": root, "datasets_dir": paths["spec"].parent, "exp": root / EXP["official"],
            "exp_tau0": root / EXP["official_tau0"], "plan": root / ANALYSIS, "stats": root / STATS}
