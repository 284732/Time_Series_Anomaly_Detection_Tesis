"""
Prova completa official su dati sintetici (F10 passo 8d): repository git in ``tmp_path`` con le config ufficiali vere
adattate ai dati sintetici e i piani prodotti dallo stesso generatore di 8c (``official_plans.build_plans``).

Dalle config ufficiali cambiano solo i campi dei compromessi dichiarati (``COMPROMISES``); tutto il resto (modelli,
iperparametri, W, step, train_step, scaler, min_range, patience, ...) è quello dei file veri. Dai piani cambia solo
``n_past`` (scalato); blocchi, livelli, δ, B e seed del bootstrap sono quelli del generatore.

Dataset sintetico: 3 gruppi × (5 macchine di valutazione + 1 di sviluppo), 12 sensori (top5 e top_k = 10 del
rolling z-score significativi), serie brevi, eventi in numero e durata variabili (prevalenza e descrittori di RQ3
diversi tra macchine). Min-max su train+test come i dati distribuiti (D-26). Nessuna lettura di dataset/.
"""

import copy
import dataclasses
import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from src.tuning import official_plans as op
from src.utils import config as cfgmod
from src.utils import frozen
from tests.fixtures import official as of
from tests.fixtures.code_freeze import add_code
from tests.fixtures.git_repo import make_repo

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("1", "2", "3")
N_EVAL_PER_GROUP = 5
EVAL = [f"machine-{g}-{i}" for g in GROUPS for i in range(1, N_EVAL_PER_GROUP + 1)]
DEV = [f"machine-{g}-{N_EVAL_PER_GROUP + 1}" for g in GROUPS]
N_SENSORS = 12
N_TRAIN, N_TEST = 1600, 1200
DATASET = "synth_trial"
DATA_DIR = "synth/data"

# Compromessi dichiarati (l'unica differenza dalle config e dai piani ufficiali)
SEEDS = [42, 43]                         # ufficiali: [42, 43, 44, 45, 46]
MAX_EPOCHS = 2                           # ufficiale: 100 (patience 10 invariata)
N_PAST = (36, 72)                        # ufficiali: (720, 1440), divisi per 20 come cal (~5000 → 320 punti)
COMPROMISES = {
    "experiment.seeds": SEEDS,
    "training.max_epochs": MAX_EPOCHS,
    "data.dataset": DATASET,
    "data.data_dir": DATA_DIR,
    "data.machines": EVAL,
    "serie (train, test)": (N_TRAIN, N_TEST),
    "sensori": N_SENSORS,
    "n_past": N_PAST,
}


# ---------------------------------------------------------------- dati
def _machine(seed: int, n_events: int, noise: float):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_TEST
    t = np.arange(n, dtype=np.float64)
    k = 3                                                         # fattori latenti: struttura lineare per la PCA
    latent = np.stack([np.sin(2 * np.pi * t / p + ph) for p, ph in zip(rng.uniform(40, 200, k),
                                                                       rng.uniform(0, 6, k))], axis=1)
    load = rng.normal(size=(k, N_SENSORS))
    x = latent @ load + noise * rng.standard_normal((n, N_SENSORS))
    x[:, -1] = 1.0                                                # sensore costante (pavimento min_range)
    train, test = x[:N_TRAIN].copy(), x[N_TRAIN:].copy()
    labels = np.zeros(N_TEST, dtype=np.int32)
    std = test.std(axis=0) + 1e-12
    starts = np.sort(rng.choice(np.arange(150, N_TEST - 150, 60), size=n_events, replace=False))
    for s in starts:
        length = int(rng.integers(5, 40))
        cols = rng.choice(N_SENSORS - 1, size=3, replace=False)
        test[s:s + length, cols] += rng.uniform(1.5, 4.0) * std[cols]
        labels[s:s + length] = 1
    both = np.vstack([train, test])
    lo, width = both.min(axis=0), np.ptp(both, axis=0)
    safe = np.where(width == 0, 1.0, width)
    train, test = (train - lo) / safe, (test - lo) / safe
    train[:, width == 0] = 0.0
    test[:, width == 0] = 0.0
    return train, test, labels


def write_dataset(root: Path) -> Path:
    """Dati in ``root/data``, spec in ``root/spec``; restituisce la cartella delle spec (``datasets_dir``)."""
    data = root / "data"
    for sub in ("train", "test", "test_label"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(EVAL + DEV):
        train, test, labels = _machine(1000 + i, n_events=2 + i % 4, noise=0.05 + 0.03 * (i % 5))
        np.savetxt(data / "train" / f"{name}.txt", train, fmt="%.6f", delimiter=",")
        np.savetxt(data / "test" / f"{name}.txt", test, fmt="%.6f", delimiter=",")
        np.savetxt(data / "test_label" / f"{name}.txt", labels, fmt="%d")
    spec = root / "spec"
    of.write_yaml(spec / "dev_eval.yaml", {"dev": DEV, "eval": EVAL})
    of.write_yaml(spec / f"{DATASET}.yaml", {
        "name": DATASET, "layout": "smd_txt", "n_features": N_SENSORS,
        "groups": {g: [m for m in EVAL + DEV if m.split("-")[1] == g] for g in GROUPS},
        "max_len_diff": None, "value_range": [0.0, 1.0], "label_values": [0, 1],
        "split_file": "dev_eval.yaml", "hashes_file": None})
    return spec


# ---------------------------------------------------------------- config e piani
def trial_experiment(rel: str) -> Dict[str, Any]:
    """Config ufficiale vera (testo del repository) con i soli compromessi dichiarati."""
    raw = cfgmod.load_yaml_strict(ROOT / rel)
    raw["experiment"]["seeds"] = list(SEEDS)
    raw["training"]["max_epochs"] = MAX_EPOCHS
    raw["data"].update(dataset=DATASET, data_dir=DATA_DIR, machines=list(EVAL))
    return raw


def build_trial_repo(root: Path) -> Dict[str, Any]:
    """Repository official sintetico, registro ``complete: true``, albero pulito."""
    make_repo(root)
    add_code(root)                               # impronta del codice in HEAD prima del registro (passo 9a)
    with open(root / ".gitignore", "a", encoding="utf-8") as fh:
        fh.write("synth/\nstore_official/\n")                      # come il .gitignore del repository
    frozen.base_path(root).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "configs" / "base.yaml", frozen.base_path(root))
    frozen.models_dir(root).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "configs" / "models").glob("*.yaml"):
        shutil.copyfile(f, frozen.models_dir(root) / f.name)
    datasets_dir = write_dataset(root / "synth")
    for rel in of.EXP.values():
        of.write_yaml(root / rel, trial_experiment(rel))
    real = op.load_sources()                                     # selected, tuning, grid: file veri (sola lettura)
    cfgs = {n: frozen.load_experiment(root, root / of.EXP[n]) for n in op.EXPERIMENTS}
    src = dataclasses.replace(real, configs=cfgs)
    plans = op.build_plans(src, n_past=N_PAST)
    of.write_yaml(root / of.ANALYSIS, copy.deepcopy(plans["analysis"]))
    of.write_yaml(root / of.STATS, copy.deepcopy(plans["stats"]))
    of.write_yaml(frozen.registry_path(root), of.registry(root, complete=True))
    of.commit(root, "prova 8d")
    return {"root": root, "datasets_dir": datasets_dir, "exp": root / of.EXP["official"],
            "exp_tau0": root / of.EXP["official_tau0"], "plan": root / of.ANALYSIS, "stats": root / of.STATS,
            "plans": plans, "real_plans": op.build_plans(real), "sources": src}


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))
