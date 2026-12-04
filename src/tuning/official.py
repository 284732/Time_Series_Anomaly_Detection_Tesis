"""
Config degli esperimenti ufficiali di F10 (passo 7): ``configs/experiments/official/official.yaml`` (τ = 0,02,
esperimento primario) e ``official_tau0.yaml`` (τ = 0, livello di preproc di RQ1b), generate da
``configs/tuning/selected.yaml`` (note del 2026-12-02 e del 2026-12-04 su D-09, D-42, D-69; D-73 P6 (ii)).

Criterio (utente, 2026-12-04): nessun valore scritto a mano. Ogni valore viene da un file sorgente verificato o da
una costante di questo modulo con il suo ID di decisione, controllata da ``tests/test_f10_official_configs.py``:
  * modelli e ``run_models``: ``selected.yaml`` tramite ``split_variant.load_selected`` (griglia, piano di tuning e
    ``derived`` di D-69 verificati), ognuno dei ``derived`` subito dopo il suo AE;
  * protocollo (device, dataset, split, preprocessing, finestre, training): ``configs/base.yaml`` tramite
    ``split_variant.split_experiment`` (split canonico verificato), con ``min_range`` = ``CANONICAL_MIN_RANGE``;
  * macchine: lista ``eval`` di ``configs/dev_machines.yaml`` (D-08, D-51), nomi espliciti nell'ordine del file;
  * seed, nomi, ``kind``, store e τ = 0: costanti sotto.
``official_tau0`` è la copia di ``official`` con nome e ``min_range`` cambiati: nient'altro (D-73 P6 (ii)).

Nessuna lettura di dati, label o risultati; il registro dei file congelati non si tocca (passo 9).
"""

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

import yaml

from src.data import manifest as mf
from src.tuning import grid as tg
from src.tuning import split_variant as sv
from src.utils import schema as _schema
from src.utils.config import load_yaml_strict
from src.utils.schema import ConfigError

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = _ROOT / "configs" / "experiments" / "official"    # C1, nota del 2026-12-04 su D-09

KIND = "official"
OFFICIAL_SEEDS = (42, 43, 44, 45, 46)        # D-09, nota del 2026-12-02
STORE_ROOT = "store_official"                # nota del 2026-12-04 su D-09 (passo 7, scelta L4 (b))
N_EVAL = 22                                  # D-08
CANONICAL_MIN_RANGE = 0.02                   # D-40: τ canonico, deve coincidere con base.yaml
TAU0_MIN_RANGE = 0.0                         # D-42, nota del 2026-12-02: livello τ = 0 di RQ1b
# file → (experiment.name, min_range; None = quello di base.yaml); ordine (primario, livello τ = 0)
EXPERIMENTS = {
    "official.yaml": ("official", None),
    "official_tau0.yaml": ("official_tau0", TAU0_MIN_RANGE),
}


def load_eval_machines(path: Union[str, Path] = tg.DEFAULT_DEV) -> Tuple[str, ...]:
    """Macchine ``eval`` di ``dev_machines.yaml`` nell'ordine del file: N_EVAL nomi distinti, disgiunti da ``dev``."""
    roles = mf.load_role_split(path)                   # liste valide, nessuna ripetizione dentro un ruolo
    ev, dev = roles["eval"], roles["dev"]
    both = sorted(set(ev) & set(dev))
    if both:
        raise ConfigError(f"{path}: macchine sia dev sia eval {both} (D-08)")
    if len(ev) != N_EVAL:
        raise ConfigError(f"{path}: attese {N_EVAL} macchine eval (D-08), trovate {len(ev)}")
    return tuple(ev)


def official_experiments(selected: sv.Selected, grid: tg.Grid, base: Mapping[str, Any],
                         eval_machines: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """{nome del file: specifica completa} dei due esperimenti ufficiali (validate con ``validate_experiment``)."""
    pre = (base.get("preprocessing") or {})
    if pre.get("min_range") != CANONICAL_MIN_RANGE:
        raise ConfigError(f"base.yaml preprocessing.min_range {pre.get('min_range')!r} diverso dal τ canonico "
                          f"{CANONICAL_MIN_RANGE} (D-40): l'esperimento primario non sarebbe più quello canonico")
    primary_name = next(n for n, tau in EXPERIMENTS.values() if tau is None)
    exp = sv.split_experiment(selected, grid, base, eval_machines, primary_name, sv.CANONICAL_FRACTIONS)
    exp["experiment"] = {"name": primary_name, "kind": KIND, "seeds": list(OFFICIAL_SEEDS)}
    exp["paths"] = {"store_root": STORE_ROOT}
    out = {}
    for file_name, (name, tau) in EXPERIMENTS.items():
        e = copy.deepcopy(exp)
        e["experiment"]["name"] = name
        if tau is not None:
            e["preprocessing"]["min_range"] = tau
        _schema.validate_experiment(copy.deepcopy(e))
        assert tuple(e) == tg.EXPERIMENT_ORDER
        out[file_name] = e
    return out


def render(selected: sv.Selected, file_name: str, exp: Mapping[str, Any], shas: Mapping[str, str]) -> str:
    """Testo YAML: intestazione (fonti, costanti con il loro ID, modelli con slot e terna di scoring) + specifica."""
    name, tau = EXPERIMENTS[file_name]
    head = [
        "# GENERATO da scripts/make_official_experiments.py (F10 passo 7): non modificare a mano, si rigenera.",
        "# Esperimento UFFICIALE (kind: official): parte solo con configs/frozen/registry.yaml complete: true, dalla",
        "# radice del repository, con albero git pulito. Lo lancia l'utente (CLAUDE.md §4, §7).",
        "# Fonti (sha256 del testo LF):",
        f"#   configs/tuning/selected.yaml  {shas['selected']}  (modelli; analisi di F9 al commit "
        f"{selected.provenance.get('analyses_commit')})",
        f"#   configs/base.yaml             {shas['base']}  (protocollo canonico, scritto per esteso, D-77)",
        f"#   configs/dev_machines.yaml     {shas['dev']}  ({N_EVAL} macchine eval, D-08, D-51)",
        "# Costanti del generatore (src/tuning/official.py):",
        f"#   seed {list(OFFICIAL_SEEDS)} (D-09, nota del 2026-12-02); store {STORE_ROOT} (nota del 2026-12-04 su D-09)",
        f"#   min_range: {CANONICAL_MIN_RANGE} nel primario (D-40), {TAU0_MIN_RANGE} in official_tau0 (D-42, nota del "
        "2026-12-02)",
        ("# Esperimento primario (τ = 0,02)." if tau is None else
         "# Livello τ = 0 di RQ1b (D-42)."),
        "# official e official_tau0 differiscono solo per experiment.name e preprocessing.min_range (D-73 P6 (ii)).",
        "# Lo scoring non è nella config: sta nel piano di analisi e nel piano statistico (passo 8).",
        "# Modelli (slot della selezione; scoring = terna selezionata, window_time_agg/sensor_agg/normalizer):",
    ]
    for m, params in exp["models"].items():
        src = (f"slot {selected.slot(m)}" if m in selected.selected else
               f"da {selected.derived[m]['from']} (D-69, non selezionato)")
        head.append(f"#   {m}: {src}; {tg._fmt(params)}; scoring {'/'.join(selected.scoring(m))}")
    body = yaml.safe_dump(dict(exp), sort_keys=False, default_flow_style=None, allow_unicode=True, width=120)
    return "\n".join(head) + "\n" + body


def generate(selected_path: Union[str, Path] = sv.DEFAULT_SELECTED, grid_path: Union[str, Path] = tg.DEFAULT_GRID,
             base_path: Union[str, Path] = tg.DEFAULT_BASE, dev_path: Union[str, Path] = tg.DEFAULT_DEV,
             plan_path: Union[str, Path] = sv.DEFAULT_PLAN) -> Dict[str, str]:
    """{nome del file: testo} dei due esperimenti ufficiali."""
    selected = sv.load_selected(selected_path, grid_path, base_path, plan_path)
    grid = tg.load_grid(grid_path)
    base = load_yaml_strict(Path(base_path))
    machines = load_eval_machines(dev_path)
    shas = {"selected": selected.sha256, "base": sv.text_sha256(base_path), "dev": sv.text_sha256(dev_path)}
    return {f: render(selected, f, e, shas) for f, e in official_experiments(selected, grid, base, machines).items()}
