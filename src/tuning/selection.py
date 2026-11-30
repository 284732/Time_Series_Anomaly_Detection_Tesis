"""
Selezione delle configurazioni di tuning di F9 (passo 4; D-41, D-39, D-57, D-69, D-74; note del 2026-11-30).

Ingressi (``load_inputs``, tutti i problemi raccolti prima di fermarsi, ``SelectionInputError``):
  1. gli esperimenti ``configs/experiments/tuning/slot_<k>.yaml`` sono uguali all'uscita del generatore
     (``grid.generate``) e il piano di tuning è valido; gli ordini di spareggio di ``grid.yaml`` coprono esattamente i
     livelli di scoring del piano;
  2. per ogni slot una sola analisi completa con ``plan_sha256`` uguale a quello del piano (oppure quella indicata);
  3. controlli 2–7 dello stadio di statistica (``src.stats.inputs._load_one``, riusato senza modifiche: id, sha256 di
     ``meta.json`` e residui, ``fit_key`` attesi ricostruiti dalla config, ``config_sha256`` nella riga del registro,
     ``machine_role`` = dev, schema e righe delle tabelle). **Regola più severa di D-73 P6 (nota del 2026-11-30 su
     D-41):** ogni avviso di ``_load_one`` (riga del registro mancante) è un errore;
  4. riga ``completed`` del registro per il run dell'analisi; ``run.json`` del run senza ``allow_eval_machines``;
     ``git`` dell'analisi con commit noto e albero pulito.

Criterio (D-41): ``ap_norm`` della tabella ``free``, ``diagnostic`` falso, scenario ``primary``, ``ts_agg`` ``last``.
Per famiglia e combinazione (slot × scoring): media sui seed per macchina, poi media sulle macchine a pesi uguali,
in ordine canonico (macchine e seed ordinati, float64) e **senza saltare i NaN**.
  * **Modelli deterministici** (``pca``, ``pca_pointwise``, ``rolling_zscore``, ``input_norm``; D-09): un solo fit
    per macchina; la «media sui seed per macchina» è il valore di quell'unico fit e la regola dei NaN vale per la
    coppia macchina-fit (nota del 2026-11-30 su D-41). Più fit per macchina di un deterministico sono un errore.
  * **Righe attese** per fit ``complete``: (scenario ``primary``, ``ts_agg`` ``last``) × ``grid.scoring_combos``
    (14 combinazioni, 7 per il modello di previsione, 1 per i native). Una riga attesa mancante, duplicata o in più è
    un **errore** (né NaN né scartata). Le combinazioni del modello di previsione con ``window_time_agg = mean`` sono
    **assenti per costruzione** (D-74): non sono NaN, non entrano tra le candidate e il loro conteggio deve coincidere
    con ``absent_rows`` di ``analysis.json`` (stesse regole di ``analysis_grid.model_levels``).
  * **Fit falliti e NaN** (solo F9, non anticipa D-44): un fit ``failed`` rende non selezionabile tutto il suo punto
    (famiglia, slot); un NaN su anche una sola coppia macchina-seed (macchina-fit per i deterministici) rende non
    selezionabile quella combinazione. Nessuna sostituzione, imputazione o rilancio; conteggio e motivo nel report.
  * Una famiglia senza combinazioni selezionabili ferma la selezione (``SelectionError``), nessun ripiego.

Spareggio solo a **parità esatta** del criterio (confronto di float, nessuna tolleranza), nell'ordine di
``grid.yaml`` (``tie_break``): 1. complessità minore (parametri addestrabili con F e W di ``tie_break.complexity`` per
gli addestrati; frazione ``n_components`` per PCA e PCA puntuale; non definita per gli altri); 2. slot più basso;
3. ordine dello scoring (``window_time_aggs``, poi ``scorings``).

Diagnostica (nessuna esclusione): fit al tetto per (famiglia, slot) col criterio di D-39 (``stopped_epoch`` =
``max_epochs`` e ``stopped_epoch`` − ``best_epoch`` < ``patience``; ``best_epoch`` nullo contato a parte); k effettivo
della PCA (``fits.n_components``) e budget effettivo (slot con k identico su tutte le macchine = stesso modello).

AE non addestrati (D-69, nota del 2026-11-30): blocco ``derived`` con l'architettura e lo scoring dell'AE selezionato e
``score_batch_size`` = ``training.batch_size``; non sono selezionati.
"""

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.pipeline import analysis_grid as ag
from src.pipeline.store import ANALYSIS_JSON, ANALYSES_DIR, Store
from src.tuning import grid as tg
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import schema as _schema

CRITERION = {"table": "free", "metric": "ap_norm", "diagnostic": False, "scenario": "primary", "ts_agg": "last"}
RANDOM = "random_baseline"
MACHINE_ROLE = "dev"                                  # D-08
SCORING_COLS = ("window_time_agg", "sensor_agg", "normalizer")
REASON_FAILED = "fit_failed"
REASON_NAN = "nan"
RUN_JSON = "run.json"
ALLOW_EVAL_KEY = "allow_eval_machines"


class SelectionInputError(RuntimeError):
    """Ingressi della selezione non validi o incoerenti: nessuna selezione."""

    def __init__(self, failures: Sequence[str]):
        self.failures = list(failures)
        super().__init__("ingressi della selezione non validi:\n  " + "\n  ".join(self.failures))


class SelectionError(RuntimeError):
    """Tabelle incoerenti con il piano (righe mancanti, duplicate, in più) o famiglia senza candidate."""


@dataclass(frozen=True)
class _PlanView:
    """Vista minima del piano statistico per ``inputs._load_one``: legge solo ``kind`` e ``machine_role``. Con
    ``__slots__`` un attributo in più letto dallo stadio di statistica diventa un ``AttributeError`` (test)."""
    __slots__ = ("kind", "machine_role")
    kind: str
    machine_role: str


@dataclass
class SlotData:
    """Un'analisi di slot verificata."""
    slot: int
    experiment: str
    analysis_id: str
    config_sha256: str
    machines: Tuple[str, ...]
    seeds: Tuple[int, ...]
    max_epochs: int
    patience: int
    batch_size: int
    free: pd.DataFrame
    fits: pd.DataFrame
    absent_rows: Mapping[str, Any] = field(default_factory=dict)
    git: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- ingressi
def _stale(files: Mapping[str, str], out: Path) -> List[str]:
    return [n for n, text in files.items()
            if not (out / n).is_file() or (out / n).read_text(encoding="utf-8") != text]


def check_tie_break_covers_plan(grid: tg.Grid, plan: ap.AnalysisPlan) -> List[str]:
    """Gli ordini di spareggio devono coprire esattamente i livelli di scoring del piano."""
    tb, out = grid.tie_break, []
    if set(tb["window_time_aggs"]) != set(plan.window_time_aggs):
        out.append(f"tie_break.window_time_aggs {list(tb['window_time_aggs'])} diversi dai livelli del piano "
                   f"{list(plan.window_time_aggs)}")
    if set(tb["scorings"]) != set(plan.scorings):
        out.append(f"tie_break.scorings {list(tb['scorings'])} diversi dalle coppie del piano {list(plan.scorings)}")
    return out


def _find_analysis(store: Store, kind: str, experiment: str, psha: str) -> Tuple[List[str], List[str]]:
    """(id delle analisi complete con questo plan_sha256, id complete con un altro piano)."""
    root = store.root / "runs" / kind / experiment / ANALYSES_DIR
    same, other = [], []
    if not root.is_dir():
        return same, other
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        f = d / ANALYSIS_JSON
        if not f.is_file():
            continue
        doc = json.loads(f.read_text(encoding="utf-8"))
        (same if doc.get("plan_sha256") == psha else other).append(d.name)
    return same, other


def load_inputs(grid: tg.Grid, plan_path: Union[str, Path], *, grid_path, base_path, dev_path,
                tuning_dir: Union[str, Path], datasets_dir: Union[str, Path],
                analysis_ids: Optional[Mapping[int, str]] = None) -> Tuple[ap.AnalysisPlan, str, Dict[int, SlotData]]:
    """Verifica e carica le K analisi di slot (vedi docstring del modulo)."""
    from src.stats import inputs as si                 # riuso dei controlli 2–7 (decisione del 2026-11-30)
    failures: List[str] = []
    tdir = Path(tuning_dir)
    try:
        plan = ap.load_analysis_plan(plan_path)
    except Exception as exc:
        raise SelectionInputError([f"piano di analisi non valido {plan_path}: {exc}"]) from None
    psha = ap.plan_sha256(plan)
    failures += check_tie_break_covers_plan(grid, plan)
    stale = _stale(tg.generate(grid_path, base_path, dev_path), tdir)
    if stale:
        raise SelectionInputError([f"esperimenti di tuning non uguali alla griglia {stale}: rigenerare con "
                                   "scripts/make_tuning_experiments.py"])
    extra = sorted(set(analysis_ids or {}) - set(grid.slots()))
    if extra:
        failures.append(f"--analysis-id per slot inesistenti {extra}")
    out: Dict[int, SlotData] = {}
    view = _PlanView(kind=tg.KIND, machine_role=MACHINE_ROLE)
    for slot in grid.slots():
        cfg = cfgmod.load_experiment(tdir / tg.SLOT_FILE.format(slot), base_path=base_path)
        p = f"slot {slot} ({cfg.name})"
        if cfg.kind != tg.KIND or tuple(cfg.seeds) != tuple(grid.seeds):
            failures.append(f"{p}: kind {cfg.kind!r} o seed {list(cfg.seeds)} diversi dalla griglia")
            continue
        store = Store(cfg.store_root)
        same, other = _find_analysis(store, cfg.kind, cfg.name, psha)
        aid = (analysis_ids or {}).get(slot)
        if aid is None:
            if len(same) != 1:
                failures.append(f"{p}: attesa una sola analisi completa con plan_sha256 {psha[:12]}…, trovate "
                                f"{same} (altre analisi con un altro piano: {other})")
                continue
            aid = same[0]
        elif aid not in same:
            failures.append(f"{p}: analisi {aid} assente, incompleta o con un altro plan_sha256")
            continue
        csha = cfgmod.config_sha256(cfg)
        warns: List[str] = []
        n_before = len(failures)
        inp = si._load_one(view, cfg, aid, {"config_sha256": csha, "plan_sha256": psha}, datasets_dir,
                           failures, warns)
        failures += [f"{w} (regola più severa di D-73 P6 nella selezione di F9: errore)" for w in warns]
        if inp is None or len(failures) > n_before:
            continue
        doc = inp.analysis_json
        rid = doc.get("run_id")
        rows = [r for r in store.read_registry() if r.get("run_id") == rid and r.get("stage") == si.ANALYZE_STAGE]
        if not any(r.get("status") == "completed" for r in rows):
            failures.append(f"{p}: nessuna riga 'completed' del registro per il run di analisi {rid}")
        rj = store.root / "runs" / cfg.kind / cfg.name / str(rid) / RUN_JSON
        if not rj.is_file():
            failures.append(f"{p}: {RUN_JSON} del run di analisi {rid} mancante")
        elif json.loads(rj.read_text(encoding="utf-8")).get(ALLOW_EVAL_KEY):
            failures.append(f"{p}: analisi lanciata con --allow-eval-machines (D-08)")
        git = doc.get("git") or {}
        if not git.get("commit") or git.get("dirty") is not False:
            failures.append(f"{p}: analisi senza commit noto o con albero modificato ({git})")
        out[slot] = SlotData(slot=slot, experiment=cfg.name, analysis_id=aid, config_sha256=csha,
                             machines=tuple(inp.machines), seeds=tuple(int(s) for s in cfg.seeds),
                             max_epochs=cfg.training.max_epochs, patience=cfg.training.patience,
                             batch_size=cfg.training.batch_size, free=inp.tables["free"], fits=inp.tables["fits"],
                             absent_rows=doc.get("absent_rows") or {}, git=git)
    if failures:
        raise SelectionInputError(failures)
    return plan, psha, out


# ---------------------------------------------------------------- complessità
def trainable_params(family: str, params: Mapping[str, Any], n_features: int, window_size: int) -> int:
    """Parametri addestrabili della rete della famiglia (pesi con ``requires_grad``), con F e W dati."""
    if family == "conv_autoencoder":
        from src.models.deep.conv_ae import ConvAutoencoderNet
        net = ConvAutoencoderNet(window_size, n_features, list(params["channels"]), int(params["latent_dim"]))
    elif family == "lstm_autoencoder":
        from src.models.deep.lstm_ae import LSTMAutoencoderNet
        net = LSTMAutoencoderNet(window_size, n_features, int(params["hidden_dim"]), int(params["latent_dim"]))
    elif family == "lstm_forecaster":
        from src.models.deep.lstm_forecaster import LSTMForecasterNet
        net = LSTMForecasterNet(n_features, int(params["hidden_dim"]))
    else:
        raise ValueError(f"parametri addestrabili non definiti per {family!r}")
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def complexity(grid: tg.Grid, family: str, slot: int) -> Optional[float]:
    """Criterio 1 dello spareggio per (famiglia, slot); None = non definito (si passa allo slot)."""
    c = grid.tie_break["complexity"]
    crit = c["by_family"].get(family)
    if crit is None:
        return None
    params = grid.models_of_slot(slot)[family]
    if crit == tg.TRAINABLE_PARAMS:
        return trainable_params(family, params, c["n_features"], c["window_size"])
    if crit == tg.N_COMPONENTS:
        return float(params["n_components"])
    raise ValueError(f"criterio di complessità {crit!r} sconosciuto")


def scoring_ranks(grid: tg.Grid, combo: Tuple[str, str, str]) -> Tuple[int, int]:
    """Posizione dello scoring nell'ordine dichiarato (criterio 3); i native hanno una sola convenzione."""
    if tuple(combo) == ag.NATIVE:
        return 0, 0
    w, s, n = combo
    tb = grid.tie_break
    return tb["window_time_aggs"].index(w), tb["scorings"].index((s, n))


# ---------------------------------------------------------------- criterio
def families(grid: tg.Grid) -> Tuple[str, ...]:
    """Famiglie selezionate: tarate (K punti) e ``untuned`` (K = 1, solo slot 1, solo scoring)."""
    return tuple(grid.families) + tuple(grid.untuned)


def criterion_rows(free: pd.DataFrame) -> pd.DataFrame:
    """Righe del criterio di D-41 (unico filtro della tabella free)."""
    m = ((free["metric"] == CRITERION["metric"]) & (free["diagnostic"] == CRITERION["diagnostic"])
         & (free["scenario"] == CRITERION["scenario"]) & (free["ts_agg"] == CRITERION["ts_agg"])
         & (free["model"] != RANDOM))
    return free[m]


def machine_value(values: np.ndarray) -> float:
    """Valore di una macchina: media sui seed (sui fit della macchina) senza saltare i NaN; un deterministico ha un
    solo fit e il valore è il suo."""
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def criterion_value(per_machine: Sequence[float]) -> float:
    """Media sulle macchine a pesi uguali, senza saltare i NaN."""
    return float(np.mean(np.asarray(per_machine, dtype=np.float64)))


def expected_fits_per_machine(deterministic: bool, n_seeds: int) -> int:
    """D-09: un fit per macchina per i deterministici, uno per seed per gli altri."""
    return 1 if deterministic else n_seeds


def _absent_expected(plan: ap.AnalysisPlan, model: str, n_complete: int) -> Dict[str, Dict[str, int]]:
    cls = _schema.model_class(model)
    if cls.native_only:
        return {}
    lv = ag.model_levels(plan, tuple(a for a in _schema.RESIDUAL_AGGS if a in cls.residual_aggs), cls.allowed_ts_aggs)
    return {r: {t: n * n_complete for t, n in c.items()} for r, c in lv.absent.items()}


def combo_table(slots: Mapping[int, SlotData], grid: tg.Grid, plan: ap.AnalysisPlan) -> pd.DataFrame:
    """Una riga per (famiglia, slot, scoring) con il criterio, lo stato e i conteggi (vedi docstring)."""
    out: List[Dict[str, Any]] = []
    full = len(plan.window_time_aggs) * len(plan.scorings)
    for slot in sorted(slots):
        sd = slots[slot]
        expected_models = grid.models_of_slot(slot)
        fits = sd.fits
        got = set(fits["model"])
        if got != set(expected_models):
            raise SelectionError(f"slot {slot}: modelli dei fit {sorted(got)} diversi da quelli dello slot "
                                 f"{sorted(expected_models)}")
        crit = criterion_rows(sd.free)
        for model in expected_models:
            where = f"slot {slot} {model}"
            fm = fits[fits["model"] == model]
            cids = sorted(set(fm["config_id"]))
            dets = sorted(set(bool(x) for x in fm["deterministic"]))
            if len(cids) != 1 or len(dets) != 1:
                raise SelectionError(f"{where}: config_id {cids} o deterministic {dets} non unici")
            det = dets[0]
            n_exp = expected_fits_per_machine(det, len(sd.seeds))
            per_m = fm.groupby("machine").size().to_dict()
            if set(per_m) != set(sd.machines) or any(n != n_exp for n in per_m.values()):
                raise SelectionError(f"{where}: fit per macchina {per_m}, attesi {n_exp} su {list(sd.machines)}")
            if not det and any(sorted(int(s) for s in g["seed"]) != sorted(sd.seeds)
                               for _, g in fm.groupby("machine")):
                raise SelectionError(f"{where}: seed dei fit diversi da {list(sd.seeds)}")
            complete = fm[fm["status"] == "complete"]
            n_failed = int((fm["status"] == "failed").sum())
            combos = tg.scoring_combos(plan, model)
            rows = crit[crit["model"] == model]
            idx = list(zip(rows["fit_key"], *(rows[c] for c in SCORING_COLS)))
            dup = [k for k, n in Counter(idx).items() if n > 1]
            if dup:
                raise SelectionError(f"{where}: righe duplicate {dup[:3]}")
            want = {(k, *c) for k in complete["fit_key"] for c in combos}
            have = set(idx)
            if want != have:
                raise SelectionError(f"{where}: righe del criterio diverse da quelle attese (D-74: solo le assenze per "
                                     f"costruzione sono ammesse); mancanti {sorted(want - have)[:3]} "
                                     f"(+{max(0, len(want - have) - 3)}), in più {sorted(have - want)[:3]}")
            absent_exp = _absent_expected(plan, model, len(complete))
            absent_got = dict(sd.absent_rows.get(model, {}))
            if absent_got != absent_exp:
                raise SelectionError(f"{where}: absent_rows di analysis.json {absent_got} diverso dall'atteso "
                                     f"{absent_exp} (assenze per costruzione, D-74)")
            n_absent = 0 if _schema.model_class(model).native_only else full - len(combos)
            rows = rows.sort_values(["machine", "seed"], kind="mergesort")
            cx = complexity(grid, model, slot)
            params = expected_models[model]
            for combo in combos:
                r = rows[(rows["window_time_agg"] == combo[0]) & (rows["sensor_agg"] == combo[1])
                         & (rows["normalizer"] == combo[2])]
                vals = r["value"].to_numpy(dtype=np.float64)
                n_nan = int(np.isnan(vals).sum())
                reasons = dict(sorted(Counter(r.loc[r["value"].isna(), "nan_reason"].fillna("?")).items()))
                per_machine = {}
                if n_failed == 0:
                    for m in sorted(sd.machines):
                        per_machine[m] = machine_value(r.loc[r["machine"] == m, "value"].to_numpy(dtype=np.float64))
                    value = criterion_value([per_machine[m] for m in sorted(sd.machines)])
                else:
                    value = float("nan")
                reason = REASON_FAILED if n_failed else (REASON_NAN if n_nan else "")
                wr, pr = scoring_ranks(grid, combo)
                out.append({"family": model, "slot": slot, "config_id": cids[0],
                            "params": cfgmod.canonical_json(params), "window_time_agg": combo[0],
                            "sensor_agg": combo[1], "normalizer": combo[2], "criterion": value,
                            "selectable": not reason, "reason": reason, "n_machines": len(sd.machines),
                            "n_fits": int(len(fm)), "n_failed_fits": n_failed, "n_nan": n_nan,
                            "nan_reasons": json.dumps(reasons, sort_keys=True), "n_absent_combos": n_absent,
                            "deterministic": det, "complexity": cx, "wta_rank": wr, "pair_rank": pr,
                            "per_machine": json.dumps(per_machine, sort_keys=True)})
    return pd.DataFrame(out)


def sort_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Ordine di D-41: criterio maggiore (parità esatta), poi complessità, slot, scoring dichiarato."""
    cx = row["complexity"]
    cx = 0.0 if cx is None or (isinstance(cx, float) and math.isnan(cx)) else float(cx)
    return (-float(row["criterion"]), cx, int(row["slot"]), int(row["wta_rank"]), int(row["pair_rank"]))


def _decided_by(a: Mapping[str, Any], b: Optional[Mapping[str, Any]]) -> str:
    if b is None:
        return "unica candidata"
    ka, kb = sort_key(a), sort_key(b)
    names = ("criterio", "complessità", "slot", "window_time_agg", "coppia di scoring")
    return next(n for n, x, y in zip(names, ka, kb) if x != y)


def select(combos: pd.DataFrame, grid: tg.Grid) -> Dict[str, Dict[str, Any]]:
    """Combinazione selezionata per famiglia, con la seconda e il criterio che ha deciso."""
    out: Dict[str, Dict[str, Any]] = {}
    for fam in families(grid):
        cand = [r for r in combos[combos["family"] == fam].to_dict("records") if r["selectable"]]
        if not cand:
            n = int((combos["family"] == fam).sum())
            raise SelectionError(f"{fam}: nessuna combinazione selezionabile su {n} (fit falliti o NaN, D-41): "
                                 "nessun ripiego automatico")
        cand.sort(key=sort_key)
        best = cand[0]
        second = cand[1] if len(cand) > 1 else None
        out[fam] = {"best": best, "second": second, "decided_by": _decided_by(best, second),
                    "n_candidates": len(cand), "n_combos": int((combos["family"] == fam).sum())}
    return out


# ---------------------------------------------------------------- diagnostica
def stopped_at_cap(best: Any, stopped: Any, max_epochs: int, patience: int) -> Optional[bool]:
    """D-39: al tetto se ``stopped`` = ``max_epochs`` e ``stopped − best`` < ``patience``; None se ``best`` è nullo."""
    if best is None or pd.isna(best):
        return None
    return int(stopped) == int(max_epochs) and int(stopped) - int(best) < int(patience)


def fits_at_cap(slots: Mapping[int, SlotData]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(conteggi per famiglia e slot, elenco dei fit al tetto) dei modelli addestrati."""
    counts, items = [], []
    for slot in sorted(slots):
        sd = slots[slot]
        for model, g in sd.fits.groupby("model", sort=True):
            if not _schema.MODEL_SCHEMAS[model].trained:
                continue
            n_cap = n_null = 0
            for r in g.sort_values(["machine", "seed"]).to_dict("records"):
                if r["status"] != "complete":
                    continue
                c = stopped_at_cap(r["best_epoch"], r["stopped_epoch"], sd.max_epochs, sd.patience)
                if c is None:
                    n_null += 1
                elif c:
                    n_cap += 1
                    items.append({"family": model, "slot": slot, "machine": r["machine"], "seed": int(r["seed"]),
                                  "best_epoch": int(r["best_epoch"]), "stopped_epoch": int(r["stopped_epoch"]),
                                  "fit_key": r["fit_key"]})
            counts.append({"family": model, "slot": slot, "n_fits": int((g["status"] == "complete").sum()),
                           "n_at_cap": n_cap, "n_best_null": n_null, "max_epochs": sd.max_epochs,
                           "patience": sd.patience})
    cols = ["family", "slot", "machine", "seed", "best_epoch", "stopped_epoch", "fit_key"]
    return pd.DataFrame(counts), pd.DataFrame(items, columns=cols)


def pca_effective_k(slots: Mapping[int, SlotData], grid: tg.Grid) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """k effettivo (``fits.n_components``) per famiglia PCA, slot e macchina; budget effettivo per famiglia =
    numero di vettori di k distinti sulle macchine; gruppi di slot con k identico su tutte le macchine."""
    rows, budget = [], {}
    for fam in (f for f in tg.FLOAT_ONLY if f in grid.families):
        vecs: Dict[Tuple[int, ...], List[int]] = {}
        for slot in sorted(slots):
            g = slots[slot].fits
            g = g[(g["model"] == fam) & (g["status"] == "complete")].sort_values("machine")
            ks = tuple(int(k) for k in g["n_components"])
            for m, k in zip(g["machine"], ks):
                rows.append({"family": fam, "slot": slot,
                             "n_components": grid.models_of_slot(slot)[fam]["n_components"], "machine": m, "k": k})
            vecs.setdefault(ks, []).append(slot)
        budget[fam] = {"k_nominal": len(slots), "k_effective": len(vecs),
                       "identical_slots": [s for s in vecs.values() if len(s) > 1]}
    return pd.DataFrame(rows), budget


# ---------------------------------------------------------------- uscite
def _scoring(row: Mapping[str, Any]) -> Dict[str, str]:
    return {c: row[c] for c in SCORING_COLS}


def derived_untrained(grid: tg.Grid, selected: Mapping[str, Mapping[str, Any]], batch_size: int
                      ) -> Dict[str, Dict[str, Any]]:
    """AE non addestrati (D-69): architettura e scoring dell'AE selezionato; ``score_batch_size`` = batch di training."""
    out = {}
    for name, spec in sorted(_schema.MODEL_SCHEMAS.items()):
        ae = spec.untrained_of
        if ae is None or ae not in selected:
            continue
        best = selected[ae]["best"]
        params = dict(grid.models_of_slot(int(best["slot"]))[ae])
        params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
        params[_schema.SCORE_BATCH_KEY] = batch_size
        out[name] = {"from": ae, "slot": int(best["slot"]), "params": params, "scoring": _scoring(best)}
    return out


def selected_document(grid: tg.Grid, selected: Mapping[str, Mapping[str, Any]], slots: Mapping[int, SlotData],
                      provenance: Mapping[str, Any]) -> Dict[str, Any]:
    """Contenuto di ``configs/tuning/selected.yaml``: scelte e provenance, nessun valore di metrica."""
    batch = {sd.batch_size for sd in slots.values()}
    if len(batch) != 1:
        raise SelectionError(f"batch_size diversi tra gli slot {sorted(batch)}")
    sel = {}
    for fam in families(grid):
        best = selected[fam]["best"]
        params = grid.models_of_slot(int(best["slot"]))[fam]
        sel[fam] = {"slot": int(best["slot"]),
                    "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
                    "scoring": _scoring(best)}
    return {"provenance": dict(provenance),
            "criterion": dict(CRITERION),
            "selected": sel,
            "derived": derived_untrained(grid, selected, batch.pop())}


def _fmt(x: Any, nd: int = 4) -> str:
    return "NaN" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def selected_at_cap(selected: Mapping[str, Mapping[str, Any]], cap_counts: pd.DataFrame,
                    cap_items: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Fit al tetto (D-39) del punto selezionato, per famiglia addestrata."""
    out = {}
    for fam, s in selected.items():
        if not _schema.MODEL_SCHEMAS[fam].trained:
            continue
        slot = int(s["best"]["slot"])
        c = cap_counts[(cap_counts["family"] == fam) & (cap_counts["slot"] == slot)].iloc[0]
        it = cap_items[(cap_items["family"] == fam) & (cap_items["slot"] == slot)]
        out[fam] = {"slot": slot, "n_fits": int(c["n_fits"]), "n_at_cap": int(c["n_at_cap"]),
                    "n_best_null": int(c["n_best_null"]),
                    "fits": [f"{r['machine']} seed {r['seed']} (best {r['best_epoch']} / stop {r['stopped_epoch']})"
                             for r in it.to_dict("records")]}
    return out


def declarations(grid: tg.Grid, pca_budget: Mapping[str, Any]) -> List[str]:
    """Dichiarazioni del report (D-41, D-74, D-69, D-57 e note del 2026-11-30)."""
    out = [
        "AP normalizzata selezionata sulle macchine dev con K punti × fino a 14 scoring per famiglia: valore "
        "ottimistico (selezione sullo stesso insieme); non riguarda RQ2, valutata sulle macchine di valutazione (D-41).",
        "Gli AE e le PCA scelgono anche window_time_agg; il modello di previsione no: l'opzione non esiste (D-74 d); le "
        "sue combinazioni con window_time_agg = mean sono assenti per costruzione, non NaN.",
        "input_norm ha K = 1 ma 14 scelte di scoring (D-41).",
        "Training e finestre non tarati: W = 100, learning_rate, weight_decay, min_delta, batch_size storici; "
        "max_epochs / patience 100 / 10 (D-39); train_step 5 (D-38).",
        "Fit al tetto (criterio di D-39) riportati senza esclusioni (D-39 invariata).",
        "Fit falliti e NaN: regola di F9 di D-41 (non anticipa D-44); deterministici con un solo fit per macchina, "
        "regola dei NaN per coppia macchina-fit (nota del 2026-11-30 su D-41).",
        "AE non addestrati: non selezionati, architettura e scoring dell'AE selezionato (D-69, nota del 2026-11-30).",
        "D-42, D-43 e D-44 (F10) si decidono dopo aver visto questo report: inevitabile (D-41).",
        "PCA su fit+es (D-06) ed epoche fisse: previste dal piano F9, non eseguite.",
    ]
    for fam, b in pca_budget.items():
        if b["identical_slots"]:
            groups = "; ".join("slot " + ", ".join(map(str, g)) for g in b["identical_slots"])
            out.append(f"{fam}: budget effettivo {b['k_effective']} configurazioni distinte su {b['k_nominal']} "
                       f"(k identico su tutte le macchine: {groups}; stesso modello).")
        else:
            out.append(f"{fam}: budget effettivo {b['k_effective']} su {b['k_nominal']} (nessuno slot con k identico "
                       "su tutte le macchine).")
    return out


def report_markdown(grid: tg.Grid, slots: Mapping[int, SlotData], combos: pd.DataFrame,
                    selected: Mapping[str, Mapping[str, Any]], cap_counts: pd.DataFrame, cap_items: pd.DataFrame,
                    pca_k: pd.DataFrame, pca_budget: Mapping[str, Any], provenance: Mapping[str, Any]) -> str:
    """Report di selezione (``reports_local/f9_selection/report.md``)."""
    L = ["# F9 passo 4: selezione delle configurazioni (esplorativo, macchine dev)", "",
         f"Commit della selezione: `{provenance.get('commit')}`; piano: `plan_sha256` "
         f"`{provenance.get('plan_sha256')}`; griglia: sha256 `{provenance.get('grid_sha256')}`.", "",
         "Criterio (D-41): `ap_norm`, tabella `free`, `diagnostic` falso, scenario `primary`, `ts_agg` `last`; media "
         "sui seed per macchina, poi sulle macchine a pesi uguali; spareggio a parità esatta: complessità, slot, "
         "scoring.", "", "## Ingressi", "", "| slot | esperimento | analysis_id | config_sha256 | commit analisi |",
         "|---|---|---|---|---|"]
    for s in sorted(slots):
        sd = slots[s]
        L.append(f"| {s} | {sd.experiment} | {sd.analysis_id} | {sd.config_sha256[:12]} | "
                 f"{str(sd.git.get('commit'))[:7]} |")
    at_cap = selected_at_cap(selected, cap_counts, cap_items)
    L += ["", "## Configurazioni selezionate", "",
          "| famiglia | slot | iperparametri | scoring | criterio | seconda (scarto) | deciso da | candidate | "
          "fit al tetto |", "|---|---|---|---|---|---|---|---|---|"]
    for fam in families(grid):
        s = selected[fam]
        b, sec = s["best"], s["second"]
        gap = "—" if sec is None else f"{_fmt(sec['criterion'])} ({_fmt(b['criterion'] - sec['criterion'])})"
        cap = "n/a" if fam not in at_cap else f"{at_cap[fam]['n_at_cap']}/{at_cap[fam]['n_fits']}"
        L.append(f"| {fam} | {b['slot']} | `{b['params']}` | {b['window_time_agg']}/{b['sensor_agg']}/"
                 f"{b['normalizer']} | {_fmt(b['criterion'])} | {gap} | {s['decided_by']} | "
                 f"{s['n_candidates']}/{s['n_combos']} | {cap} |")
    L += ["", "## Fit al tetto delle configurazioni selezionate (criterio di D-39)", ""]
    for fam, c in at_cap.items():
        if c["n_at_cap"]:
            L.append(f"- **{fam}** (slot {c['slot']}): **sì**, {c['n_at_cap']} fit su {c['n_fits']} al tetto: "
                     + "; ".join(c["fits"]) + ".")
        else:
            L.append(f"- **{fam}** (slot {c['slot']}): nessun fit al tetto su {c['n_fits']}.")
        if c["n_best_null"]:
            L.append(f"  - `best_epoch` nullo: {c['n_best_null']}.")
    ns = combos[~combos["selectable"]]
    L += ["", "## Combinazioni non selezionabili (D-41)", ""]
    if ns.empty:
        L.append("Nessuna: nessun fit fallito, nessun NaN.")
    else:
        for r in ns.to_dict("records"):
            L.append(f"- {r['family']} slot {r['slot']} {r['window_time_agg']}/{r['sensor_agg']}/{r['normalizer']}: "
                     f"{r['reason']} (fit falliti {r['n_failed_fits']}, NaN {r['n_nan']} {r['nan_reasons']}).")
    ab = combos.drop_duplicates(["family", "slot"])
    ab = ab[ab["n_absent_combos"] > 0]
    L += ["", "## Assenze per costruzione (D-74, non NaN)", ""]
    L += [f"- {r['family']} slot {r['slot']}: {r['n_absent_combos']} combinazioni assenti"
          for r in ab.to_dict("records")] or ["Nessuna."]
    L += ["", "## Fit al tetto per famiglia e slot (D-39)", "",
          "| famiglia | " + " | ".join(f"s{s}" for s in sorted(slots)) + " | totale |",
          "|---|" + "---|" * (len(slots) + 1)]
    for fam, g in cap_counts.groupby("family", sort=False):
        cells = [f"{int(r['n_at_cap'])}/{int(r['n_fits'])}" for r in g.sort_values("slot").to_dict("records")]
        L.append(f"| {fam} | " + " | ".join(cells) + f" | {int(g['n_at_cap'].sum())}/{int(g['n_fits'].sum())} |")
    L += ["", "## PCA: k effettivo (min–max sulle macchine)", "", "| famiglia | slot | n_components | k |",
          "|---|---|---|---|"]
    if not pca_k.empty:
        for (fam, s), g in pca_k.groupby(["family", "slot"], sort=True):
            L.append(f"| {fam} | {s} | {g['n_components'].iloc[0]} | {g['k'].min()}–{g['k'].max()} |")
    L += ["", "## Dichiarazioni", ""] + [f"- {d}" for d in declarations(grid, pca_budget)]
    return "\n".join(L) + "\n"
