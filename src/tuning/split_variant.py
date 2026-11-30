"""
Esperimenti del passo 5 di F9 (D-46): le configurazioni selezionate (``configs/tuning/selected.yaml``, passo 4) con lo
split canonico 60/20/20 (D-05) e con la variante 70/15/15, sulle 6 macchine dev, seed della griglia.

``load_selected`` verifica ``selected.yaml`` contro la griglia e il piano di tuning (``ConfigError`` altrimenti):
  * chiavi esatte; ``provenance.grid_sha256`` = sha256 di ``grid.yaml`` (testo con fine riga LF, quindi indipendente
    da ``core.autocrlf``); criterio = quello di D-41 (``selection.CRITERION``);
  * ``selected``: esattamente le famiglie della griglia (tarate e ``untuned``); per ognuna slot esistente, ``params``
    uguali al punto della griglia di quello slot e scoring tra le combinazioni che il piano produce per il modello
    (``grid.scoring_combos``): la riga del confronto esiste per costruzione;
  * ``derived`` (D-69, nota del 2026-11-30): uguale a ``selection.derived_untrained`` ricalcolato dalle scelte, con
    ``score_batch_size`` = ``training.batch_size`` di ``base.yaml``.

``split_experiment`` costruisce la specifica completa (stile D-77: nulla si eredita) con i blocchi fissi di
``base.yaml`` (``grid._base_blocks``, stesso controllo dei blocchi), le macchine dev, i modelli selezionati più i
``derived`` (ognuno subito dopo il suo AE: ordine di V1 di F8) e le frazioni dello split. L'unica differenza tra i due
esperimenti è ``experiment.name`` e ``split.fractions`` (test). Le frazioni canoniche devono essere quelle di
``base.yaml``: il nome del file le dichiara.

Nessuna lettura di dati, label o risultati; i fit e le analisi li lancia l'utente.
"""

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

import yaml

from src.tuning import grid as tg
from src.tuning import selection as sel
from src.utils import analysis_plan as ap
from src.utils import schema as _schema
from src.utils.config import canonical_json, load_yaml_strict
from src.utils.schema import ConfigError

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTED = _ROOT / "configs" / "tuning" / "selected.yaml"
DEFAULT_PLAN = _ROOT / "configs" / "analysis" / "tuning.yaml"

CANONICAL_FRACTIONS = (0.6, 0.2, 0.2)          # D-05, protocollo canonico (deve coincidere con base.yaml)
VARIANT_FRACTIONS = (0.7, 0.15, 0.15)          # D-46, unica variante
SPLIT_MODE = "split3"
# file → (nome dell'esperimento, etichetta, frazioni); l'ordine è (canonico, variante)
SPLITS = {
    "split_60_20_20.yaml": ("f9_split_60_20_20", "60_20_20", CANONICAL_FRACTIONS),
    "split_70_15_15.yaml": ("f9_split_70_15_15", "70_15_15", VARIANT_FRACTIONS),
}
SELECTED_KEYS = ("provenance", "criterion", "selected", "derived")
ENTRY_KEYS = ("slot", "params", "scoring")
DERIVED_KEYS = ("from", "slot", "params", "scoring")


def text_sha256(path: Union[str, Path]) -> str:
    """sha256 del file con fine riga LF (CRLF → LF): uguale all'hash dei byte per un checkout LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def grid_sha256s(path: Union[str, Path]) -> Tuple[str, ...]:
    """Hash ammessi per ``provenance.grid_sha256``: quello dei byte (come lo calcola ``scripts/f9_select.py``) e
    quello del testo LF (stesso file con un'altra impostazione di ``core.autocrlf``)."""
    raw = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return tuple(dict.fromkeys((raw, text_sha256(path))))


@dataclass(frozen=True)
class Selected:
    """Contenuto verificato di ``selected.yaml``."""
    selected: Dict[str, Dict[str, Any]]          # famiglia → {slot, params, scoring}
    derived: Dict[str, Dict[str, Any]]           # AE non addestrato → {from, slot, params, scoring}
    provenance: Dict[str, Any]
    sha256: str                                  # text_sha256 del file

    def models(self) -> Dict[str, Dict[str, Any]]:
        """{modello: params} nell'ordine dell'esperimento: famiglie in ordine, ogni ``derived`` dopo il suo AE."""
        out: Dict[str, Dict[str, Any]] = {}
        for fam, e in self.selected.items():
            out[fam] = copy.deepcopy(e["params"])
            for name, d in sorted(self.derived.items()):
                if d["from"] == fam:
                    out[name] = copy.deepcopy(d["params"])
        return out

    def scoring(self, model: str) -> Tuple[str, str, str]:
        """(window_time_agg, sensor_agg, normalizer) selezionato (o derivato) per il modello."""
        e = self.selected.get(model) or self.derived[model]
        return tuple(e["scoring"][c] for c in sel.SCORING_COLS)

    def slot(self, model: str) -> int:
        return int((self.selected.get(model) or self.derived[model])["slot"])


def _exact(d: Any, keys: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(d, Mapping) or set(d) != set(keys):
        got = sorted(d) if isinstance(d, Mapping) else type(d).__name__
        raise ConfigError(f"{where}: chiavi attese {list(keys)}, trovate {got}")
    return d


def _plain(params: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}


def validate_selected(raw: Any, grid: tg.Grid, grid_sha256: Sequence[str], plan: ap.AnalysisPlan, batch_size: int,
                      sha256: str = "") -> Selected:
    """Verifica ``selected.yaml`` (vedi docstring del modulo); ``grid_sha256``: hash ammessi (``grid_sha256s``)."""
    _exact(raw, SELECTED_KEYS, "selected.yaml")
    prov = raw["provenance"] if isinstance(raw["provenance"], Mapping) else {}
    if prov.get("grid_sha256") not in tuple(grid_sha256):
        raise ConfigError(f"selected.yaml: provenance.grid_sha256 {prov.get('grid_sha256')!r} diverso dallo sha256 "
                          f"di grid.yaml {list(grid_sha256)}")
    if dict(raw["criterion"] or {}) != dict(sel.CRITERION):
        raise ConfigError(f"selected.yaml: criterion {raw['criterion']} diverso da quello di D-41 {sel.CRITERION}")
    fams = sel.families(grid)
    chosen = _exact(raw["selected"], fams, "selected.yaml selected")
    out: Dict[str, Dict[str, Any]] = {}
    best: Dict[str, Dict[str, Any]] = {}
    for fam in fams:                                       # ordine della griglia, non del file
        e = _exact(chosen[fam], ENTRY_KEYS, f"selected.{fam}")
        slot = e["slot"]
        allowed = (1,) if fam in grid.untuned else tuple(grid.slots())
        if not isinstance(slot, int) or isinstance(slot, bool) or slot not in allowed:
            raise ConfigError(f"selected.{fam}.slot {slot!r} non tra {list(allowed)}")
        want = _plain(grid.models_of_slot(slot)[fam])
        if canonical_json(e["params"]) != canonical_json(want):
            raise ConfigError(f"selected.{fam}.params {e['params']} diversi dal punto dello slot {slot} {want}")
        sc = _exact(e["scoring"], sel.SCORING_COLS, f"selected.{fam}.scoring")
        combo = tuple(sc[c] for c in sel.SCORING_COLS)
        if combo not in tg.scoring_combos(plan, fam):
            raise ConfigError(f"selected.{fam}.scoring {combo} non prodotto dal piano di tuning per {fam}")
        out[fam] = {"slot": slot, "params": want, "scoring": {c: sc[c] for c in sel.SCORING_COLS}}
        best[fam] = {"best": {"slot": slot, **out[fam]["scoring"]}}
    expected = sel.derived_untrained(grid, best, batch_size)
    derived = raw["derived"] or {}
    if not isinstance(derived, Mapping) or set(derived) != set(expected):
        raise ConfigError(f"selected.yaml derived: attesi {sorted(expected)}, trovati "
                          f"{sorted(derived) if isinstance(derived, Mapping) else derived!r}")
    for name, d in derived.items():
        _exact(d, DERIVED_KEYS, f"derived.{name}")
        if canonical_json(d) != canonical_json(expected[name]):
            raise ConfigError(f"derived.{name} {d} diverso da quello ricalcolato dalle scelte {expected[name]} "
                              "(D-69, nota del 2026-11-30)")
    return Selected(selected=out, derived={k: copy.deepcopy(expected[k]) for k in sorted(expected)},
                    provenance=copy.deepcopy(dict(prov)), sha256=sha256)


def load_selected(selected_path: Union[str, Path] = DEFAULT_SELECTED, grid_path: Union[str, Path] = tg.DEFAULT_GRID,
                  base_path: Union[str, Path] = tg.DEFAULT_BASE,
                  plan_path: Union[str, Path] = DEFAULT_PLAN) -> Selected:
    grid = tg.load_grid(grid_path)
    base = load_yaml_strict(Path(base_path))
    plan = ap.load_analysis_plan(plan_path)
    batch = (base.get("training") or {}).get("batch_size")
    return validate_selected(load_yaml_strict(Path(selected_path)), grid, grid_sha256s(grid_path), plan, batch,
                             sha256=text_sha256(selected_path))


def split_experiment(selected: Selected, grid: tg.Grid, base: Mapping[str, Any], dev_machines: Sequence[str],
                     name: str, fractions: Sequence[float]) -> Dict[str, Any]:
    """Specifica completa dell'esperimento (validata con ``validate_experiment``)."""
    fixed = tg._base_blocks(base, grid)
    split = fixed["split"]
    if split.get("mode") != SPLIT_MODE or tuple(split.get("fractions") or ()) != CANONICAL_FRACTIONS:
        raise ConfigError(f"base.yaml split {split} diverso dal canonico {SPLIT_MODE} {list(CANONICAL_FRACTIONS)} "
                          "(D-05): i nomi dei file del passo 5 non sarebbero più veri")
    models = selected.models()
    exp = {
        "experiment": {"name": name, "kind": tg.KIND, "seeds": list(grid.seeds)},
        "paths": {"store_root": grid.store_root},
        "device": fixed["device"],
        "data": {**fixed["data"], "machines": list(dev_machines)},
        "split": {"mode": SPLIT_MODE, "fractions": list(fractions)},
        "preprocessing": fixed["preprocessing"],
        "windows": fixed["windows"],
        "training": fixed["training"],
        "models": models,
        "run_models": list(models),
    }
    _schema.validate_experiment(copy.deepcopy(exp))
    assert tuple(exp) == tg.EXPERIMENT_ORDER
    return exp


def _fmt_scoring(combo: Sequence[str]) -> str:
    return "/".join(combo)


def render(selected: Selected, file_name: str, exp: Mapping[str, Any]) -> str:
    """Testo YAML dell'esperimento: intestazione (fonti, split, modelli) + specifica."""
    _, label, fractions = SPLITS[file_name]
    canonical = tuple(fractions) == CANONICAL_FRACTIONS
    head = [
        "# GENERATO da scripts/make_split_experiments.py (F9 passo 5, D-46): non modificare a mano, si rigenera.",
        "# Fonti: configs/tuning/selected.yaml (passo 4); configs/base.yaml (protocollo canonico, valori scritti per",
        "# esteso: nulla si eredita, stile D-77); configs/dev_machines.yaml (6 macchine dev, D-08, D-51).",
        f"# sha256 di selected.yaml (testo LF): {selected.sha256}",
        "# Lo lancia l'utente (CLAUDE.md §4).",
        ("# Split fit/es/cal 60/20/20: protocollo canonico (D-05). Fit delle famiglie tarate e di input_norm già "
         "nello store" if canonical else
         "# Split fit/es/cal 70/15/15: variante esplorativa di D-46 (D-05 invariata). Tutti i fit sono nuovi"),
        ("# (stessi fit_key degli slot selezionati); nuovi solo gli AE non addestrati." if canonical else
         "# (le frazioni entrano nel fit_key)."),
        "# Confronto descrittivo: scripts/f9_split_compare.py. Unica differenza tra i due file: nome e frazioni.",
        "# Modelli (slot della selezione; scoring letto dal confronto):",
    ]
    for m, params in exp["models"].items():
        src = (f"slot {selected.slot(m)}" if m in selected.selected else
               f"da {selected.derived[m]['from']} (D-69, non selezionato)")
        head.append(f"#   {m}: {src}; {tg._fmt(params)}; scoring {_fmt_scoring(selected.scoring(m))}")
    body = yaml.safe_dump(dict(exp), sort_keys=False, default_flow_style=None, allow_unicode=True, width=120)
    return "\n".join(head) + "\n" + body


def generate(selected_path: Union[str, Path] = DEFAULT_SELECTED, grid_path: Union[str, Path] = tg.DEFAULT_GRID,
             base_path: Union[str, Path] = tg.DEFAULT_BASE, dev_path: Union[str, Path] = tg.DEFAULT_DEV,
             plan_path: Union[str, Path] = DEFAULT_PLAN) -> Dict[str, str]:
    """{nome del file: testo} dei due esperimenti del passo 5."""
    selected = load_selected(selected_path, grid_path, base_path, plan_path)
    grid = tg.load_grid(grid_path)
    base = load_yaml_strict(Path(base_path))
    dev = tg.load_dev_machines(dev_path)
    return {f: render(selected, f, split_experiment(selected, grid, base, dev, name, fr))
            for f, (name, _, fr) in SPLITS.items()}
