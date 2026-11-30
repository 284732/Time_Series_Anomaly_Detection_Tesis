"""
Confronto descrittivo dello split di F9 (passo 5, D-46): esperimento 60/20/20 contro 70/15/15 con le configurazioni
selezionate (``configs/experiments/tuning/split_*.yaml``, ``src/tuning/split_variant.py``), stesso piano di tuning
(``configs/analysis/tuning.yaml``). Nessuna statistica inferenziale: niente IC, test o regole a quattro esiti.

Controlli preliminari (tutti i problemi raccolti, poi ``CompareInputError``; nessun confronto se uno fallisce):
  1. **ingressi**: le due config sono uguali all'uscita del generatore e gli ``slot_<k>.yaml`` a quella della griglia;
     ``plan_sha256`` del piano = quello registrato in ``selected.yaml``; per ogni esperimento una sola analisi completa
     con quel piano; controlli 2–7 dello stadio di statistica (``stats.inputs._load_one``, avvisi = errori come nella
     selezione di F9); riga ``completed`` del registro; ``run.json`` senza ``allow_eval_machines``; commit noto, albero
     pulito, stesso commit per le due analisi dello split; le analisi degli slot selezionati sono quelle registrate in
     ``selected.yaml`` (``analysis_id`` e ``config_sha256``);
  2. **fit_payload**: per ogni (modello, macchina, seed) i payload dei due esperimenti differiscono solo in ``split``;
  3. **coerenza con la selezione**: nel 60/20/20 le famiglie selezionate (e ``input_norm``) hanno gli stessi
     ``fit_key`` dello slot selezionato e righe ``free`` identiche bit a bit (stesso fit, stesso piano);
  4. **punti di valutazione ed eventi (D-46)**, per macchina, ricalcolati da dati, label e config con le funzioni della
     pipeline (``segment_bounds``, ``windows.eval_mask``, ``protocol._segments``, ``analysis_grid._measure``):
     confini del test, maschera di valutazione di ogni scenario (array identici), confini degli eventi nella regione
     valutata, posizioni del contesto del test (ultimi W−1 punti del train, D-32), ``data_version`` e versione delle
     label; poi legame con ciò che le analisi e i fit hanno usato: ``n_eval_points``, ``n_events`` e ``prevalence``
     di ogni riga ``free`` uguali ai ricalcolati, e nei ``meta.json`` dei fit confini del test, ``n_train`` e
     lunghezze dei residui del test e del contesto.
     **Limite (da dichiarare):** le tabelle non salvano le posizioni; il legame con le analisi passa da conteggi e
     prevalenza per riga e dai segmenti dei ``meta.json``, non da un confronto di posizioni salvate. In F8 il controllo
     confrontava solo ``n_eval_points`` e ``n_events`` per riga e riportava il numero di differenze (atteso 0), senza
     fermarsi (``scripts/protocol_switch_report.py::_deltas``).

Lettura (fissata prima dei run; righe ``free``, ``diagnostic`` falso, scenario ``primary``, ``ts_agg`` ``last``,
combinazione di scoring selezionata o derivata per ogni modello; metriche ``ap_norm``, secondarie ``roc_auc`` e
``ap``; VUS-PR non è nella tabella ``free``):
  * valore per macchina = media sui seed senza saltare i NaN (un fit ``failed`` conta come NaN); Δ = 70/15/15 −
    60/20/20 per macchina; per modello: media sulle 6 macchine nei due split (criterio di D-41) e loro differenza,
    mediana, minimo e massimo dei Δ, macchine con Δ > 0 / < 0 / = 0, Δ NaN;
  * solo per gli addestrati: mediana di |Δ| accanto alla mediana sulle macchine della deviazione standard tra seed
    (ddof = 1) in ciascuno split, senza soglie né giudizi;
  * Δ(DL − PCA): ``pca`` a finestre (D-37) contro le 3 famiglie addestrate, per macchina e media sulle macchine nei
    due split; «attraversa δ» = il valore nei due split sta da parti opposte di +δ o di −δ (fatto descrittivo,
    δ = 0,05 di D-30);
  * addestrato − non addestrato (D-69), appaiato per macchina e seed, media sui seed e sulle macchine nei due split;
  * diagnostica dei fit: fit falliti, al tetto (criterio di D-39), epoche, finestre di fit / es / cal.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.data.manifest import build_manifest, load_dataset_spec, spec_path_for
from src.data.segments import segment_bounds
from src.data.windows import SCENARIOS, eval_mask
from src.evaluation.protocol import _segments
from src.pipeline import analysis_grid as ag
from src.pipeline.store import Store
from src.tuning import grid as tg
from src.tuning import selection as sel
from src.tuning import split_variant as sv
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import schema as _schema

METRICS = ("ap_norm", "roc_auc", "ap")            # free; VUS-PR assente dalla tabella free (da dichiarare)
PRIMARY_METRIC = "ap_norm"
SCENARIO, TS_AGG = "primary", "last"              # analisi primaria di RQ2 (D-20), come il criterio di D-41
REFERENCE = "pca"                                 # riferimento di RQ2 (D-37)
DL_FAMILIES = ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster")   # famiglia confermativa (D-36, D-74)
DELTA = 0.05                                      # D-30; nessuna chiave di config prima del piano statistico di F10
SEED_SD_DDOF = 1
MEASURE_COLS = ("n_eval_points", "n_events", "prevalence")
ROW_KEY = ("fit_key", "scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg", "metric", "diagnostic")
PREVALENCE_RTOL = 1e-12                           # prevalence passa da CSV: confronto relativo, i conteggi esatti
LABELS = tuple(label for _, label, _ in sv.SPLITS.values())      # (canonico, variante)


class CompareInputError(RuntimeError):
    """Ingressi del confronto non validi o controlli preliminari falliti: nessun confronto."""

    def __init__(self, failures: Sequence[str]):
        self.failures = list(failures)
        super().__init__("controlli del confronto falliti:\n  " + "\n  ".join(self.failures))


class CompareError(RuntimeError):
    """Tabelle incoerenti con le config (righe o fit mancanti, duplicati)."""


@dataclass
class AnalysisData:
    """Un'analisi verificata (esperimento dello split o slot selezionato)."""
    label: str
    experiment: str
    cfg: Any
    analysis_id: str
    config_sha256: str
    machines: Tuple[str, ...]
    seeds: Tuple[int, ...]
    free: pd.DataFrame
    fits: pd.DataFrame
    payloads: Dict[str, Dict[str, Any]]
    git: Dict[str, Any]


# ---------------------------------------------------------------- ingressi
def non_dev_machines(tuning_dir: Union[str, Path], dev_machines: Sequence[str], base_path) -> List[str]:
    """Macchine non dev nelle config degli split (D-08): si controlla dalle sole config, prima di leggere dati,
    label, store o tabelle. Una config illeggibile è un errore dello stesso tipo."""
    out, dev = [], set(dev_machines)
    for fname in sv.SPLITS:
        cfg = cfgmod.load_experiment(Path(tuning_dir) / fname, base_path=base_path)
        ms = cfg.data.machines
        bad = sorted(set(ms) - dev) if isinstance(ms, (list, tuple)) else ([] if ms == "dev" else [str(ms)])
        if bad:
            out.append(f"{fname}: macchine non dev {bad} (D-08: il confronto dello split usa solo le macchine dev)")
    return out


def load_analysis(cfg, psha: str, aid: Optional[str], datasets_dir, failures: List[str], label: str
                  ) -> Optional[AnalysisData]:
    """Stessi controlli della selezione di F9 (``selection.load_inputs``) per un'analisi."""
    from src.stats import inputs as si
    p = f"{label} ({cfg.name})"
    if cfg.kind != tg.KIND:
        failures.append(f"{p}: kind {cfg.kind!r}, atteso {tg.KIND!r}")
        return None
    store = Store(cfg.store_root)
    same, other = sel._find_analysis(store, cfg.kind, cfg.name, psha)
    if aid is None:
        if len(same) != 1:
            failures.append(f"{p}: attesa una sola analisi completa con plan_sha256 {psha[:12]}…, trovate {same} "
                            f"(altre analisi con un altro piano: {other})")
            return None
        aid = same[0]
    elif aid not in same:
        failures.append(f"{p}: analisi {aid} assente, incompleta o con un altro plan_sha256")
        return None
    csha = cfgmod.config_sha256(cfg)
    warns: List[str] = []
    n_before = len(failures)
    view = sel._PlanView(kind=tg.KIND, machine_role=sel.MACHINE_ROLE)
    inp = si._load_one(view, cfg, aid, {"config_sha256": csha, "plan_sha256": psha}, datasets_dir, failures, warns)
    failures += [f"{w} (regola più severa di D-73 P6, come nella selezione di F9: errore)" for w in warns]
    if inp is None or len(failures) > n_before:
        return None
    doc = inp.analysis_json
    rid = doc.get("run_id")
    rows = [r for r in store.read_registry() if r.get("run_id") == rid and r.get("stage") == si.ANALYZE_STAGE]
    if not any(r.get("status") == "completed" for r in rows):
        failures.append(f"{p}: nessuna riga 'completed' del registro per il run di analisi {rid}")
    rj = store.root / "runs" / cfg.kind / cfg.name / str(rid) / sel.RUN_JSON
    if not rj.is_file():
        failures.append(f"{p}: {sel.RUN_JSON} del run di analisi {rid} mancante")
    elif json.loads(rj.read_text(encoding="utf-8")).get(sel.ALLOW_EVAL_KEY):
        failures.append(f"{p}: analisi lanciata con --allow-eval-machines (D-08)")
    git = dict(doc.get("git") or {})
    if not git.get("commit") or git.get("dirty") is not False:
        failures.append(f"{p}: analisi senza commit noto o con albero modificato ({git})")
    return AnalysisData(label=label, experiment=cfg.name, cfg=cfg, analysis_id=aid, config_sha256=csha,
                        machines=tuple(inp.machines), seeds=tuple(int(s) for s in cfg.seeds),
                        free=inp.tables["free"], fits=inp.tables["fits"], payloads=dict(inp.payloads), git=git)


def load_inputs(selected: sv.Selected, plan_path: Union[str, Path], *, selected_path, grid_path, base_path,
                dev_path, tuning_dir: Union[str, Path], datasets_dir: Union[str, Path],
                analysis_ids: Optional[Mapping[str, str]] = None
                ) -> Tuple[ap.AnalysisPlan, Dict[str, AnalysisData], Dict[int, AnalysisData]]:
    """Analisi dei due split e degli slot selezionati, verificate (controllo 1 della docstring)."""
    failures: List[str] = []
    tdir = Path(tuning_dir)
    plan = ap.load_analysis_plan(plan_path)
    psha = ap.plan_sha256(plan)
    if psha != selected.provenance.get("plan_sha256"):
        failures.append(f"plan_sha256 del piano {psha[:12]}… diverso da quello della selezione "
                        f"{str(selected.provenance.get('plan_sha256'))[:12]}…")
    stale = sel._stale(sv.generate(selected_path, grid_path, base_path, dev_path, plan_path), tdir)
    stale += sel._stale(tg.generate(grid_path, base_path, dev_path), tdir)
    if stale:
        raise CompareInputError([f"esperimenti non uguali all'uscita dei generatori {stale}: rigenerare con "
                                 "scripts/make_split_experiments.py o scripts/make_tuning_experiments.py"])
    extra = sorted(set(analysis_ids or {}) - set(LABELS))
    if extra:
        failures.append(f"--analysis-id per split inesistenti {extra} (ammessi {list(LABELS)})")
    grid = tg.load_grid(grid_path)
    splits: Dict[str, AnalysisData] = {}
    for fname, (name, label, fractions) in sv.SPLITS.items():
        cfg = cfgmod.load_experiment(tdir / fname, base_path=base_path)
        if cfg.name != name or tuple(cfg.split.fractions) != tuple(fractions) \
                or tuple(cfg.seeds) != tuple(grid.seeds):
            failures.append(f"{fname}: nome, frazioni o seed diversi dal generatore")
            continue
        d = load_analysis(cfg, psha, (analysis_ids or {}).get(label), datasets_dir, failures, label)
        if d is not None:
            splits[label] = d
    commits = {d.git.get("commit") for d in splits.values()}
    if len(commits) > 1:
        failures.append(f"analisi dei due split su commit diversi {sorted(map(str, commits))}")
    slots: Dict[int, AnalysisData] = {}
    analyses = selected.provenance.get("analyses") or {}
    for slot in sorted({selected.slot(f) for f in selected.selected}):
        prov = analyses.get(slot) or analyses.get(str(slot))
        if not prov:
            failures.append(f"slot {slot}: analisi non registrata in selected.yaml")
            continue
        cfg = cfgmod.load_experiment(tdir / tg.SLOT_FILE.format(slot), base_path=base_path)
        if cfg.name != prov.get("experiment") or cfgmod.config_sha256(cfg) != prov.get("config_sha256"):
            failures.append(f"slot {slot}: esperimento o config_sha256 diversi da quelli di selected.yaml")
            continue
        d = load_analysis(cfg, psha, prov.get("analysis_id"), datasets_dir, failures, f"slot {slot}")
        if d is not None:
            slots[slot] = d
    if failures:
        raise CompareInputError(failures)
    return plan, splits, slots


# ---------------------------------------------------------------- controlli 2 e 3
def _fit_index(d: AnalysisData) -> Tuple[Dict[Tuple[str, str, Optional[int]], str], List[str]]:
    out, dup = {}, []
    for r in d.fits.to_dict("records"):
        key = (r["model"], r["machine"], None if bool(r["deterministic"]) else int(r["seed"]))
        if key in out:
            dup.append(f"{d.label}: più fit per {key}")
        out[key] = r["fit_key"]
    return out, dup


def check_payloads(a: AnalysisData, b: AnalysisData) -> List[str]:
    """Controllo 2: per ogni (modello, macchina, seed) payload uguali salvo ``split``, e ``split`` diverso."""
    ia, fa = _fit_index(a)
    ib, fb = _fit_index(b)
    failures = fa + fb
    if set(ia) != set(ib):
        failures.append(f"fit diversi tra {a.label} e {b.label}: solo in {a.label} {sorted(set(ia) - set(ib))[:3]}, "
                        f"solo in {b.label} {sorted(set(ib) - set(ia))[:3]}")
    for key in sorted(set(ia) & set(ib), key=str):
        pa, pb = dict(a.payloads[ia[key]]), dict(b.payloads[ib[key]])
        if pa.get("split") == pb.get("split"):
            failures.append(f"{key}: split uguale nei due esperimenti ({pa.get('split')})")
        for p, d in ((pa, a), (pb, b)):
            if p.get("split") != d.cfg.split.fit_payload():
                failures.append(f"{key} {d.label}: split del payload {p.get('split')} diverso dalla config")
        pa.pop("split", None)
        pb.pop("split", None)
        if pa != pb:
            diff = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
            failures.append(f"{key}: fit_payload diversi anche in {diff}")
    return failures


def _same(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x == y) | (np.isnan(x) & np.isnan(y))


def check_selection_identity(canonical: AnalysisData, slots: Mapping[int, AnalysisData], selected: sv.Selected
                             ) -> Tuple[List[str], int]:
    """Controllo 3: righe ``free`` delle famiglie selezionate nel 60/20/20 = righe dello slot selezionato."""
    failures, n = [], 0
    cols = list(ROW_KEY) + ["value", "nan_reason", *MEASURE_COLS]
    for fam in selected.selected:
        sd = slots[selected.slot(fam)]
        ka = set(canonical.fits.loc[canonical.fits["model"] == fam, "fit_key"])
        kb = set(sd.fits.loc[sd.fits["model"] == fam, "fit_key"])
        if ka != kb or not ka:
            failures.append(f"{fam}: fit_key del 60/20/20 diversi da quelli dello slot {selected.slot(fam)} "
                            f"(solo split {sorted(ka - kb)[:3]}, solo slot {sorted(kb - ka)[:3]})")
            continue
        ra = canonical.free.loc[canonical.free["model"] == fam, cols]
        rb = sd.free.loc[sd.free["model"] == fam, cols]
        m = ra.merge(rb, on=list(ROW_KEY), how="outer", suffixes=("_a", "_b"), indicator=True)
        one = int((m["_merge"] != "both").sum())
        if one:
            failures.append(f"{fam}: {one} righe free in uno solo tra 60/20/20 e slot {selected.slot(fam)}")
        m = m[m["_merge"] == "both"]
        bad = ~_same(m["value_a"].to_numpy(float), m["value_b"].to_numpy(float))
        for c in ("nan_reason", "n_eval_points", "n_events"):
            bad |= m[f"{c}_a"].fillna("").astype(str).to_numpy() != m[f"{c}_b"].fillna("").astype(str).to_numpy()
        bad |= ~_same(m["prevalence_a"].to_numpy(float), m["prevalence_b"].to_numpy(float))
        if bad.any():
            failures.append(f"{fam}: {int(bad.sum())} righe free diverse dallo slot {selected.slot(fam)} "
                            "(attese identiche bit a bit: stesso fit, stesso piano)")
        n += len(m)
    return failures, n


# ---------------------------------------------------------------- controllo 4: posizioni
def _manifest(cfg, datasets_dir):
    return build_manifest(load_dataset_spec(spec_path_for(cfg.data.dataset, datasets_dir)), cfg.data.data_dir)


def _positions(cfg, n_train: int, labels: np.ndarray) -> Dict[str, Any]:
    """Posizioni ricavate dalla config e dalle label di una macchina (coordinate del test, contesto nel train)."""
    w, step = cfg.windows.window_size, cfg.windows.step
    segs = segment_bounds(n_train, len(labels), cfg.split, w)
    out: Dict[str, Any] = {"test": (segs.test.start, segs.test.stop), "n_test": segs.n_test, "n_train": segs.n_train,
                           "context": (segs.cal.stop - (w - 1), segs.cal.stop), "window_size": w, "step": step,
                           "segments": {k: (getattr(segs, k).start, getattr(segs, k).stop)
                                        for k in ("fit", "es", "cal")}, "scenarios": {}}
    for scen in SCENARIOS:
        mask = eval_mask(segs.n_test, w, step, scen, segs.mode)
        idx = np.flatnonzero(mask)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        events = [(int(s) + lo, int(e) + lo) for s, e in _segments(np.asarray(labels)[lo:hi])]
        out["scenarios"][scen] = {"mask": mask, "region": (lo, hi), "events": events,
                                  "measure": ag._measure(labels, mask)}
    return out


def recompute_positions(cfgs: Mapping[str, Any], datasets_dir) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Dict],
                                                                        Dict[str, Dict[str, Any]], List[str]]:
    """Controllo 4, parte da dati e config. Ritorna (tabella per macchina e scenario, misure attese per (macchina,
    scenario), fatti per macchina, errori). Legge train (solo la lunghezza), test (solo la lunghezza) e label."""
    labels_ = list(cfgs)
    failures: List[str] = []
    machines = {lab: tuple(cfgs[lab].data.machines) for lab in labels_}
    if len(set(machines.values())) != 1:
        return pd.DataFrame(), {}, {}, [f"macchine diverse tra gli split {machines}"]
    mans = {lab: _manifest(cfgs[lab], datasets_dir) for lab in labels_}
    rows, measures, facts = [], {}, {}
    for m in machines[labels_[0]]:
        vers = {lab: (mans[lab].data_version(m), mans[lab].labels_version(m)) for lab in labels_}
        if len(set(vers.values())) != 1:
            failures.append(f"{m}: data_version o versione delle label diverse tra gli split {vers}")
            continue
        train, test, labels = mans[labels_[0]].load(m)
        pos = {lab: _positions(cfgs[lab], len(train), labels) for lab in labels_}
        a, rest = pos[labels_[0]], [pos[lab] for lab in labels_[1:]]
        for b in rest:
            for k in ("test", "n_test", "n_train", "context", "window_size", "step"):
                if a[k] != b[k]:
                    failures.append(f"{m}: {k} diverso tra gli split ({a[k]} contro {b[k]})")
            for scen in SCENARIOS:
                sa, sb = a["scenarios"][scen], b["scenarios"][scen]
                if not np.array_equal(sa["mask"], sb["mask"]):
                    failures.append(f"{m} {scen}: maschera di valutazione diversa tra gli split")
                for k in ("region", "events", "measure"):
                    if sa[k] != sb[k]:
                        failures.append(f"{m} {scen}: {k} diverso tra gli split")
        facts[m] = {"n_train": a["n_train"], "n_test": a["n_test"], "test": a["test"], "window_size": a["window_size"],
                    "context": a["context"]}
        for scen in SCENARIOS:
            s = a["scenarios"][scen]
            measures[(m, scen)] = s["measure"]
            row = {"machine": m, "scenario": scen, "n_train": a["n_train"], "n_test": a["n_test"],
                   "test_start": a["test"][0], "test_stop": a["test"][1], "context_start": a["context"][0],
                   "context_stop": a["context"][1], "eval_start": s["region"][0], "eval_stop": s["region"][1],
                   **s["measure"], "events": ";".join(f"{x}-{y}" for x, y in s["events"])}
            for lab in labels_:
                for k, (lo, hi) in pos[lab]["segments"].items():
                    row[f"{k}_{lab}"] = f"{lo}-{hi}"
            rows.append(row)
    return pd.DataFrame(rows), measures, facts, failures


def check_table_positions(d: AnalysisData, measures: Mapping[Tuple[str, str], Mapping[str, Any]]) -> List[str]:
    """Controllo 4, legame con l'analisi: n_eval_points, n_events, prevalence di ogni riga free = ricalcolati."""
    failures = []
    f = d.free
    for (m, scen), want in sorted(measures.items()):
        r = f[(f["machine"] == m) & (f["scenario"] == scen)]
        if r.empty:
            continue                                     # scenario non nel piano
        bad = (r["n_eval_points"].astype(int) != want["n_eval_points"]) | (r["n_events"].astype(int) != want["n_events"])
        bad |= ~np.isclose(r["prevalence"].to_numpy(float), want["prevalence"], rtol=PREVALENCE_RTOL, atol=0.0)
        if bad.any():
            failures.append(f"{d.label} {m} {scen}: {int(bad.sum())} righe free con punti, eventi o prevalenza "
                            f"diversi dai ricalcolati {want}")
    missing = sorted(set(f["machine"]) - {m for m, _ in measures})
    if missing:
        failures.append(f"{d.label}: macchine delle tabelle senza posizioni ricalcolate {missing}")
    return failures


def check_meta_positions(d: AnalysisData, facts: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Controllo 4, legame con i fit: segmenti e lunghezze dei residui del test e del contesto nei meta.json."""
    failures = []
    store = Store(d.cfg.store_root)
    for r in d.fits.to_dict("records"):
        if r["status"] != "complete":
            continue
        meta = store.read_meta(r["fit_key"])
        fx = facts.get(r["machine"])
        if meta is None or fx is None:
            failures.append(f"{d.label} {r['fit_key']}: meta.json o posizioni ricalcolate mancanti")
            continue
        sg = meta.get("segments") or {}
        if (list(sg.get("test") or []) != list(fx["test"]) or sg.get("n_test") != fx["n_test"]
                or sg.get("n_train") != fx["n_train"] or (sg.get("cal") or [None, None])[1] != fx["context"][1]):
            failures.append(f"{d.label} {r['fit_key']} ({r['model']}, {r['machine']}): segmenti del meta.json {sg} "
                            f"diversi dai ricalcolati {fx}")
        for name, res in (meta.get("residuals") or {}).items():
            if res.get("segment") == "test" and res.get("n_timestamps") != fx["n_test"]:
                failures.append(f"{d.label} {r['fit_key']} {name}: n_timestamps {res.get('n_timestamps')} ≠ "
                                f"n_test {fx['n_test']}")
            if res.get("segment") == "test_ctx_head" and (res.get("context") != fx["window_size"] - 1
                                                          or res.get("n_timestamps") != fx["n_test"]):
                failures.append(f"{d.label} {r['fit_key']} {name}: contesto {res.get('context')} o n_timestamps "
                                f"{res.get('n_timestamps')} diversi da W−1 = {fx['window_size'] - 1} / {fx['n_test']}")
    return failures


# ---------------------------------------------------------------- lettura
def selected_rows(d: AnalysisData, selected: sv.Selected) -> pd.DataFrame:
    """Righe free della lettura: metriche, scenario, ts_agg e combinazione di scoring del modello."""
    f = d.free
    base = ((f["scenario"] == SCENARIO) & (f["ts_agg"] == TS_AGG) & (f["diagnostic"] == False)  # noqa: E712
            & f["metric"].isin(METRICS))
    parts = []
    for model in selected.models():
        w, s, n = selected.scoring(model)
        parts.append(f[base & (f["model"] == model) & (f["window_time_agg"] == w) & (f["sensor_agg"] == s)
                       & (f["normalizer"] == n)])
    return pd.concat(parts, ignore_index=True)[["model", "machine", "seed", "fit_key", "metric", "value"]]


def machine_values(d: AnalysisData, selected: sv.Selected) -> pd.DataFrame:
    """Per (modello, metrica, macchina): media sui seed senza saltare i NaN (fit failed = NaN), deviazione standard
    tra seed (ddof = 1, solo addestrati), conteggi. Una riga attesa mancante o duplicata è un errore."""
    rows = selected_rows(d, selected)
    idx = {}
    for r in rows.to_dict("records"):
        k = (r["fit_key"], r["metric"])
        if k in idx:
            raise CompareError(f"{d.label}: righe duplicate per {k}")
        idx[k] = float(r["value"])
    out = []
    for model in selected.models():
        trained = _schema.MODEL_SCHEMAS[model].trained
        fm_all = d.fits[d.fits["model"] == model]
        dets = sorted(set(bool(x) for x in fm_all["deterministic"]))
        if len(dets) != 1:
            raise CompareError(f"{d.label} {model}: deterministic non unico {dets}")
        n_exp = sel.expected_fits_per_machine(dets[0], len(d.seeds))
        for m in sorted(d.machines):
            fm = fm_all[fm_all["machine"] == m].sort_values("seed", kind="mergesort")
            if len(fm) != n_exp:
                raise CompareError(f"{d.label} {model} {m}: {len(fm)} fit, attesi {n_exp}")
            for metric in METRICS:
                vals, n_failed = [], 0
                for r in fm.to_dict("records"):
                    if r["status"] != "complete":
                        vals.append(float("nan"))
                        n_failed += 1
                    elif (r["fit_key"], metric) in idx:
                        vals.append(idx[(r["fit_key"], metric)])
                    else:
                        raise CompareError(f"{d.label} {model} {m}: riga {metric} mancante per il fit {r['fit_key']}")
                v = np.asarray(vals, dtype=np.float64)
                sd = float(np.std(v, ddof=SEED_SD_DDOF)) if trained and len(v) > 1 and not np.isnan(v).any() \
                    else float("nan")
                out.append({"model": model, "metric": metric, "machine": m, "value": sel.machine_value(v),
                            "seed_sd": sd, "n_fits": len(v), "n_nan": int(np.isnan(v).sum()), "n_failed": n_failed,
                            "trained": trained})
    return pd.DataFrame(out)


def per_machine(mv: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Valori dei due split per (modello, metrica, macchina) e Δ = variante − canonico."""
    a, b = LABELS
    key = ["model", "metric", "machine"]
    m = mv[a].merge(mv[b], on=key, how="outer", suffixes=(f"_{a}", f"_{b}"), indicator=True)
    if (m["_merge"] != "both").any():
        raise CompareError(f"righe di lettura presenti in un solo split: {m.loc[m['_merge'] != 'both', key].values[:3]}")
    out = m[key].copy()
    out["trained"] = m[f"trained_{a}"].to_numpy()
    for lab in LABELS:
        for c in ("value", "seed_sd", "n_nan", "n_failed"):
            out[f"{c}_{lab}"] = m[f"{c}_{lab}"].to_numpy()
    out["delta"] = out[f"value_{b}"] - out[f"value_{a}"]
    out["abs_delta"] = out["delta"].abs()
    return out


def _finite(x: pd.Series) -> np.ndarray:
    v = x.to_numpy(dtype=np.float64)
    return v[np.isfinite(v)]


def _med(v: np.ndarray) -> float:
    return float(np.median(v)) if len(v) else float("nan")


def summary(pm: pd.DataFrame) -> pd.DataFrame:
    """Per (modello, metrica): media sulle macchine nei due split (criterio di D-41, NaN propagati) e loro differenza;
    mediana, minimo, massimo dei Δ finiti; segni; |Δ| e deviazione standard tra seed (solo addestrati)."""
    a, b = LABELS
    out = []
    for (model, metric), g in pm.groupby(["model", "metric"], sort=False):
        g = g.sort_values("machine")
        d = _finite(g["delta"])
        trained = bool(g["trained"].iloc[0])
        ma = sel.criterion_value(g[f"value_{a}"].to_numpy(float))
        mb = sel.criterion_value(g[f"value_{b}"].to_numpy(float))
        out.append({"model": model, "metric": metric, "trained": trained, "n_machines": len(g),
                    f"mean_{a}": ma, f"mean_{b}": mb, "delta_of_means": mb - ma,
                    "median_delta": _med(d), "min_delta": float(d.min()) if len(d) else float("nan"),
                    "max_delta": float(d.max()) if len(d) else float("nan"),
                    "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()), "n_zero": int((d == 0).sum()),
                    "n_delta_nan": int(len(g) - len(d)),
                    "median_abs_delta": _med(np.abs(d)) if trained else float("nan"),
                    f"median_seed_sd_{a}": _med(_finite(g[f"seed_sd_{a}"])) if trained else float("nan"),
                    f"median_seed_sd_{b}": _med(_finite(g[f"seed_sd_{b}"])) if trained else float("nan")})
    return pd.DataFrame(out)


def _crosses(x: float, y: float, level: float) -> bool:
    """x e y da parti opposte (strette) di ``level``; False se uno dei due non è finito."""
    return bool(np.isfinite(x) and np.isfinite(y) and (x - level) * (y - level) < 0)


def dl_vs_pca(pm: pd.DataFrame, delta: float = DELTA) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Δ(DL − PCA) per macchina e media sulle macchine nei due split; segno e attraversamento di ±δ (descrittivi)."""
    a, b = LABELS
    mach, summ = [], []
    for metric in METRICS:
        ref = pm[(pm["model"] == REFERENCE) & (pm["metric"] == metric)].set_index("machine").sort_index()
        for dl in DL_FAMILIES:
            g = pm[(pm["model"] == dl) & (pm["metric"] == metric)].set_index("machine").sort_index()
            if g.empty or ref.empty:
                continue
            if list(g.index) != list(ref.index):
                raise CompareError(f"{dl} e {REFERENCE}: macchine diverse")
            da = (g[f"value_{a}"] - ref[f"value_{a}"]).to_numpy(float)
            db = (g[f"value_{b}"] - ref[f"value_{b}"]).to_numpy(float)
            for i, m in enumerate(g.index):
                mach.append({"metric": metric, "model": dl, "reference": REFERENCE, "machine": m,
                             f"delta_{a}": da[i], f"delta_{b}": db[i], "change": db[i] - da[i],
                             "sign_changed": bool(np.isfinite(da[i]) and np.isfinite(db[i])
                                                  and np.sign(da[i]) != np.sign(db[i])),
                             "crosses_plus_delta": _crosses(da[i], db[i], delta),
                             "crosses_minus_delta": _crosses(da[i], db[i], -delta)})
            ma, mb = sel.criterion_value(da), sel.criterion_value(db)
            mm = pd.DataFrame(mach[-len(g):])
            summ.append({"metric": metric, "model": dl, "reference": REFERENCE, "delta_level": delta,
                         f"mean_delta_{a}": ma, f"mean_delta_{b}": mb, "change": mb - ma,
                         "sign_changed": bool(np.isfinite(ma) and np.isfinite(mb) and np.sign(ma) != np.sign(mb)),
                         "crosses_plus_delta": _crosses(ma, mb, delta),
                         "crosses_minus_delta": _crosses(ma, mb, -delta),
                         "n_machines_sign_changed": int(mm["sign_changed"].sum()),
                         "n_machines_crossing_plus_delta": int(mm["crosses_plus_delta"].sum()),
                         "n_machines_crossing_minus_delta": int(mm["crosses_minus_delta"].sum())})
    return pd.DataFrame(mach), pd.DataFrame(summ)


def trained_vs_untrained(splits: Mapping[str, AnalysisData], selected: sv.Selected
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Addestrato − non addestrato (D-69), appaiato per macchina e seed; media sui seed (NaN propagati, un fit
    mancante o failed = NaN), poi sulle macchine, nei due split."""
    a, b = LABELS
    per = {}
    for lab, d in splits.items():
        rows = selected_rows(d, selected)
        for name, der in selected.derived.items():
            ae = der["from"]
            for metric in METRICS:
                for m in sorted(d.machines):
                    diffs = []
                    for s in d.seeds:
                        def val(model):
                            r = rows[(rows["model"] == model) & (rows["machine"] == m) & (rows["seed"] == s)
                                     & (rows["metric"] == metric)]
                            return float(r["value"].iloc[0]) if len(r) == 1 else float("nan")
                        diffs.append(val(ae) - val(name))
                    per[(lab, ae, name, metric, m)] = sel.machine_value(np.asarray(diffs, dtype=np.float64))
    mach, summ = [], []
    for name, der in selected.derived.items():
        ae = der["from"]
        for metric in METRICS:
            machines = sorted(next(iter(splits.values())).machines)
            va = np.array([per[(a, ae, name, metric, m)] for m in machines])
            vb = np.array([per[(b, ae, name, metric, m)] for m in machines])
            for i, m in enumerate(machines):
                mach.append({"metric": metric, "trained": ae, "untrained": name, "machine": m,
                             f"diff_{a}": va[i], f"diff_{b}": vb[i], "change": vb[i] - va[i]})
            ma, mb = sel.criterion_value(va), sel.criterion_value(vb)
            summ.append({"metric": metric, "trained": ae, "untrained": name, f"mean_diff_{a}": ma,
                         f"mean_diff_{b}": mb, "change": mb - ma})
    return pd.DataFrame(mach), pd.DataFrame(summ)


def fits_diagnostics(splits: Mapping[str, AnalysisData]) -> pd.DataFrame:
    """Per split e modello: fit, falliti, al tetto (D-39) e mediane di epoche e finestre."""
    out = []
    for lab, d in splits.items():
        t = d.cfg.training
        for model, g in d.fits.groupby("model", sort=True):
            c = g[g["status"] == "complete"]
            trained = _schema.MODEL_SCHEMAS[model].trained
            caps = [sel.stopped_at_cap(r["best_epoch"], r["stopped_epoch"], t.max_epochs, t.patience)
                    for r in c.to_dict("records")] if trained else []

            def med(col):
                v = pd.to_numeric(c[col], errors="coerce").to_numpy(float)
                return _med(v[np.isfinite(v)])
            out.append({"split": lab, "model": model, "n_fits": len(g), "n_failed": int((g["status"] == "failed").sum()),
                        "n_at_cap": sum(1 for x in caps if x) if trained else None,
                        "n_best_null": sum(1 for x in caps if x is None) if trained else None,
                        "median_stopped_epoch": med("stopped_epoch") if trained else float("nan"),
                        "median_best_epoch": med("best_epoch") if trained else float("nan"),
                        "median_n_fit_windows": med("n_fit_windows"), "median_n_es_windows": med("n_es_windows"),
                        "median_n_cal_windows": med("n_cal_windows")})
    df = pd.DataFrame(out)
    for c in ("n_at_cap", "n_best_null"):
        df[c] = df[c].astype("Int64")                    # conteggi interi; vuoti per i non addestrati
    return df


def pretty(label: str) -> str:
    """Etichetta dello split per il testo: ``60_20_20`` → ``60/20/20``."""
    return label.replace("_", "/")


def declarations(delta: float = DELTA) -> List[str]:
    """Dichiarazioni del confronto (testo del report e della nota su D-46)."""
    a, b = (pretty(x) for x in LABELS)
    return [
        "Confronto esplorativo e descrittivo sulle 6 macchine dev: nessun IC, nessun test, nessuna regola a quattro "
        "esiti; D-05 invariata.",
        f"Effetti confusi: {b} rispetto a {a} cambia insieme i dati di fit (+1/6), il segmento es (early stopping) e "
        "il segmento cal (normalizer, soglie); lo scaler si fitta su un fit più lungo (D-65).",
        f"Ottimismo della selezione: le configurazioni sono scelte sul {a} con lo stesso criterio; il loro valore nel "
        f"{a} è ottimistico, quindi il Δ delle famiglie selezionate tende a essere negativo anche senza un effetto "
        "dello split (scarti tra prima e seconda combinazione 0,001–0,005, nota «Fatto» su D-41).",
        "Controllo parziale: gli AE non addestrati e input_norm non hanno pesi appresi dai dati, ma architettura e "
        "scoring (o il solo scoring) vengono dalla selezione (derived, D-69); il loro Δ isola soprattutto l'effetto di "
        "scaler (fit) e normalizer (cal), senza eliminare l'ottimismo della scelta dello scoring. Nello scenario "
        "primary il contesto del test non entra (D-20, D-32).",
        "Punti di valutazione ed eventi: posizioni ricalcolate da dati, label e config con le funzioni della pipeline; "
        "il legame con le analisi passa da n_eval_points, n_events e prevalence di ogni riga e dai segmenti dei "
        "meta.json, perché le tabelle non salvano le posizioni.",
        "VUS-PR non è nella tabella free: metriche ap_norm (primaria), roc_auc e ap.",
        f"«Attraversa δ» (δ = {delta}, D-30) è un fatto descrittivo sui valori nei due split, non un esito di "
        "equivalenza o superiorità.",
        "Deviazione standard tra seed con ddof = 1 (3 seed), solo per i modelli addestrati.",
    ]


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None or x is pd.NA:
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "sì" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    return "NaN" if math.isnan(x) else f"{x:.{nd}f}"


def _md_table(df: pd.DataFrame, cols: Sequence[str], nd: int = 4) -> List[str]:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[list(cols)].to_dict("records"):
        lines.append("| " + " | ".join(_fmt(r[c], nd) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return lines


def report_markdown(checks: Mapping[str, Any], summ: pd.DataFrame, dl_summ: pd.DataFrame, tvu_summ: pd.DataFrame,
                    diag: pd.DataFrame, provenance: Mapping[str, Any], delta: float = DELTA) -> str:
    a, b = LABELS
    lines = [f"# F9 passo 5: confronto descrittivo dello split ({pretty(a)} contro {pretty(b)}, D-46)", "",
             "Esperimento esplorativo sulle macchine dev. Valori descrittivi; nessuna statistica inferenziale.", "",
             "## Provenienza", ""]
    lines += [f"- {k}: {v}" for k, v in provenance.items()]
    lines += ["", "## Controlli preliminari", ""]
    lines += [f"- {k}: {v}" for k, v in checks.items()]
    p = summ[summ["metric"] == PRIMARY_METRIC]
    lines += ["", f"## {PRIMARY_METRIC}: media sulle macchine nei due split e Δ = {pretty(b)} − {pretty(a)}", ""]
    lines += _md_table(p, ["model", f"mean_{a}", f"mean_{b}", "delta_of_means", "median_delta", "min_delta",
                           "max_delta", "n_pos", "n_neg", "n_zero", "n_delta_nan"])
    lines += ["", f"## {PRIMARY_METRIC}: |Δ| e deviazione standard tra seed (solo addestrati)", ""]
    lines += _md_table(p[p["trained"]], ["model", "median_abs_delta", f"median_seed_sd_{a}", f"median_seed_sd_{b}"])
    for metric in METRICS[1:]:
        lines += ["", f"## {metric} (secondaria)", ""]
        lines += _md_table(summ[summ["metric"] == metric], ["model", f"mean_{a}", f"mean_{b}", "delta_of_means",
                                                            "median_delta", "n_pos", "n_neg"])
    lines += ["", f"## Δ(DL − {REFERENCE}) nei due split (δ = {delta}, descrittivo)", ""]
    if not dl_summ.empty:
        lines += _md_table(dl_summ, ["metric", "model", f"mean_delta_{a}", f"mean_delta_{b}", "change",
                                     "sign_changed", "crosses_plus_delta", "crosses_minus_delta",
                                     "n_machines_sign_changed", "n_machines_crossing_plus_delta",
                                     "n_machines_crossing_minus_delta"])
    lines += ["", "## Addestrato − non addestrato (D-69), media sulle macchine", ""]
    if not tvu_summ.empty:
        lines += _md_table(tvu_summ, ["metric", "trained", "untrained", f"mean_diff_{a}", f"mean_diff_{b}", "change"])
    lines += ["", "## Diagnostica dei fit", ""]
    lines += _md_table(diag, ["split", "model", "n_fits", "n_failed", "n_at_cap", "n_best_null",
                              "median_stopped_epoch", "median_n_fit_windows", "median_n_es_windows",
                              "median_n_cal_windows"], nd=1)
    lines += ["", "## Dichiarazioni", ""] + [f"- {x}" for x in declarations(delta)]
    return "\n".join(lines) + "\n"
