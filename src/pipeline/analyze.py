"""
Stadio di analisi (F6, D-72): tabelle ``free`` / ``thr`` / ``fits`` (6b, funzioni pure in ``analysis_grid``) ed
esportazione legacy facoltativa (6a) dai residui dello store, identità e pubblicazione dell'analisi.

``run_analysis``:
  1. validazione dell'esperimento (come ``fit``) e del piano; con ``kind: official`` (F10 passo 6b) config ricaricata
     da ``repo_root``, flag, percorsi, cartella corrente, appaiamento, registro dei file congelati (config e piano)
     e solo macchine eval (``src/utils/frozen.py``);
  2. controlli preliminari bloccanti, senza lock e senza scritture: coerenza piano–esperimento (D-24, D-60), divisione
     dev/eval del dataset (C11), macchine di valutazione rifiutate negli esperimenti esplorativi salvo
     ``allow_eval_machines`` (F9 passo 1, nota su D-08), manifest, hash e contenuto di ogni macchina (le label lette
     sono quelle dell'hash, C13), segmenti, storia di cal per le soglie mobili (C15, ``thresholds.check_history``), ``meta.json`` di ogni fit
     pianificato (fit mancante, segmenti diversi o campo non classificato = errore);
  3. id provvisorio (D-72 B12; nessun array letto: gli sha256 sono nei ``meta.json``) e rifiuto anticipato se
     l'analisi esiste già;
  4. lock dello store; rilettura dei ``meta.json`` e id definitivo (un ``fit`` concorrente può aver rifatto un fit
     ``failed`` tra il punto 3 e il lock); nuovo controllo; ``begin_run`` (stage ``analyze``, ``plan_sha256``);
  5. per macchina: train, test e label (riletti una volta con verifica degli hash, C13) e geometria; riga della
     tabella ``machines`` (descrittori di D-43 da train e test, mai le label: ``data_descriptors``, F10 passo 3); baseline random per seed (tutte le
     politiche, V12); per fit la riga di ``fits`` e, se ``complete``, i residui del piano (``analysis_grid.residual_names``:
     ``cal``, ``test`` e, con ``test_context``, ``test_ctx_head``; mai ``es``, D-04) con ``get_residuals`` e il gettone
     del lock (verifica sha256, eventuale rigenerazione), poi score, righe ``free`` e ``thr``;
  6. tabelle e, se il piano la chiede, esportazione legacy nella cartella temporanea del run; ``analysis.json`` per
     ultimo (componenti dell'id, modelli con righe native, conteggi di C5, costanti di C14, righe NaN per motivo,
     righe assenti per modello e motivo, ``absent_rows``: F8 passo 4, D-74);
     rinomina atomica in ``analyses/<analysis_id>/``, ``run.json`` nel run, ``finish_run``.
Errori: il run si chiude ``failed`` (``interrupted`` per ``KeyboardInterrupt``) e la cartella temporanea resta per
``clean-tmp``. Codici di uscita (passo 7): 0, 1 fit ``failed``, 2 dati o piano non validi / analisi già presente,
3 store occupato, 4 pubblicazione non riuscita, 130 interruzione.

Livelli per modello (F8 passo 4, D-74): un modello non native ha righe solo per i ``window_time_agg`` del piano che il
fit ha salvato (``residual_aggs`` di ``meta.json``) e per i ``ts_agg`` ammessi dalla classe (``allowed_ts_aggs``). Per
il modello di previsione restano solo ``last``/``last``: le altre combinazioni sono **assenti** (non NaN) e contate in
``absent_rows``. ``check_models_for_plan`` (controllo preliminare, codice 2) rifiuta un piano che lascerebbe un modello
senza righe e l'esportazione legacy con un modello fuori da ``registry.LEGACY_NUCLEUS``.

Seed dell'esportazione legacy: quello del ciclo di ``main.py`` (``seeds[0]`` per i deterministici). La colonna ``seed``
delle tabelle usa ``set_seed_value`` del ``meta.json`` (V12).
"""

import copy
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.data.manifest import ManifestError, build_manifest, load_dataset_spec, spec_path_for
from src.data.segments import segment_bounds
from src.data.windows import cal_mask, eval_mask
from src.evaluation import metrics as mt
from src.evaluation import scoring
from src.evaluation import thresholds as th
from src.pipeline import analysis_grid as ag
from src.pipeline import data_descriptors as dd
from src.pipeline import fit as fitmod
from src.pipeline import residual_cache as rc
from src.pipeline.store import ANALYSIS_JSON, AnalysisExists, Store, new_run_id
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from src.utils import provenance
from src.utils.log import close_run_logging, get_logger, setup_run_logging
from src.utils.schema import MODEL_SCHEMAS, ConfigError

ANALYSIS_FORMAT = 1
RUN_JSON = "run.json"
THREADS_KEY = "threads"                          # blocco dei thread in run.json (nota del 2026-12-01 su D-72)
THREADS_LOG_PREFIX = "thread del run:"           # riga INFO di run.log scritta all'avvio del run
STAGE = "analyze"
_log = get_logger("analyze")


class AnalysisRefused(RuntimeError):
    """Analisi rifiutata prima di iniziare (kind, piano non ancora supportato, dataset senza dev/eval)."""


class AnalysisPreflightError(RuntimeError):
    """Controlli preliminari falliti (dati, manifest, fit mancanti): nessuna scrittura."""

    def __init__(self, failures: Sequence[str]):
        self.failures = list(failures)
        super().__init__("controlli preliminari falliti:\n  " + "\n  ".join(self.failures))


class LabelsChangedError(ManifestError):
    """File delle label cambiato durante l'esecuzione (dopo i controlli preliminari): hash atteso e trovato (C13).
    Distinto da label non valide (controllo preliminare). Sottoclasse di ManifestError: codice 2 alla CLI."""


def _load_labels(manifest, machine: str):
    """Label per le metriche, rilette con verifica degli hash (C13); un file delle label cambiato durante
    l'esecuzione dà ``LabelsChangedError`` con hash atteso e trovato."""
    return _load_machine(manifest, machine)[2]


def _load_machine(manifest, machine: str):
    """(train, test, label) riletti con verifica degli hash (C13), una sola lettura per macchina (F10 passo 3): le
    label vanno solo alle metriche, train e test ai descrittori di D-43 (che non ricevono le label)."""
    from src.data.manifest import LABEL_FILE_KIND
    from src.utils.provenance import file_sha256
    try:
        return manifest.load(machine)
    except ManifestError:
        rec = manifest.entry(machine).files[LABEL_FILE_KIND]
        found = file_sha256(manifest.root / rec.relpath)
        if found != rec.sha256:
            raise LabelsChangedError([f"{machine}: il file delle label {rec.relpath} è cambiato durante l'esecuzione "
                                      f"(hash atteso {rec.sha256}, trovato {found}); nessuna analisi pubblicata "
                                      "(D-72 C13)"]) from None
        raise


@dataclass(frozen=True)
class AnalysisReport:
    run_id: str
    run_dir: Path
    analysis_id: str
    analysis_dir: Path
    counts: Dict[str, int]
    run_recorded: bool = True        # False: analisi completa, run.json o registro non aggiornati (V13)
    nan_reasons: Optional[Dict[str, Dict[str, int]]] = None   # tabella → motivo → righe NaN (= analysis.json)


# ---------------------------------------------------------------- ingressi
def _plan(plan: Union[Mapping[str, Any], str, Path]) -> ap.AnalysisPlan:
    if isinstance(plan, (str, Path)):
        return ap.load_analysis_plan(plan)
    if isinstance(plan, Mapping):
        return ap.validate_plan(copy.deepcopy(dict(plan)))
    raise TypeError(f"piano non valido: {type(plan).__name__} (attesa una mappa o un percorso YAML)")


def check_models_for_plan(plan: ap.AnalysisPlan, cfg) -> None:
    """Coerenza piano–modelli verificabile senza dati (F8 passo 4, D-74), ``ConfigError`` (codice 2):
      * l'esportazione legacy accetta solo i modelli con corrispettivo storico (``registry.LEGACY_NUCLEUS``,
        ``legacy_export.refused_models``);
      * ogni modello non native deve avere almeno un livello di ``window_time_agg`` e uno di ``ts_agg`` tra quelli del
        piano (``analysis_grid.model_levels`` con le aggregazioni della classe): altrimenti non avrebbe righe."""
    from src.pipeline.legacy_export import refused_models
    from src.utils.schema import RESIDUAL_AGGS, model_class
    if plan.legacy_export is not None:
        bad = refused_models(cfg.run_models)
        if bad:
            raise ConfigError(f"legacy_export: modelli {bad} senza corrispettivo in main.py, ammessi solo quelli di "
                              "registry.LEGACY_NUCLEUS (D-74, D-69); togliere legacy_export dal piano o il modello da "
                              "run_models")
    for m in cfg.run_models:
        cls = model_class(m)
        if cls.native_only:
            continue
        lv = ag.model_levels(plan, tuple(a for a in RESIDUAL_AGGS if a in cls.residual_aggs), cls.allowed_ts_aggs)
        for what, levels, have in (("window_time_agg", plan.window_time_aggs, lv.window_time_aggs),
                                   ("ts_agg", plan.ts_aggs, lv.ts_aggs)):
            if not have:
                raise ConfigError(f"{m}: nessun livello di {what} del piano {list(levels)} è disponibile per il "
                                  f"modello (residui {list(cls.residual_aggs)}, ts_agg ammessi "
                                  f"{list(cls.allowed_ts_aggs or plan.ts_aggs)}): il modello non avrebbe righe (D-74)")


def _preflight(cfg, plan: ap.AnalysisPlan, datasets_dir, allow_eval_machines: bool = False, repo_root=None):
    official = cfg.kind == "official"
    if official:                      # flag, config, registro, voce di config e piano (passo 6b, nota su D-09)
        reg = frozen.check_official_start(cfg, repo_root, allow_eval_machines, "analyze")
        frozen.check_analysis_plan(reg, cfg, plan, repo_root)
    ap.check_plan_for_experiment(plan, cfg)
    check_models_for_plan(plan, cfg)
    spec = load_dataset_spec(spec_path_for(cfg.data.dataset, datasets_dir))
    if spec.split_file is None:
        raise AnalysisRefused(f"dataset {spec.name!r} senza divisione dev/eval (split_file: null): machine_role non "
                              "definito, analisi rifiutata (D-72 C11)")
    try:
        manifest = build_manifest(spec, cfg.data.data_dir)
    except ManifestError as exc:
        raise AnalysisPreflightError(exc.failures) from None
    failures: List[str] = []
    try:
        machines = manifest.resolve(cfg.data.machines)
    except Exception as exc:
        raise AnalysisPreflightError([f"data.machines: {exc}"]) from None
    if official:                      # prima di leggere dati e store
        refusal = frozen.non_eval_refusal("analyze", machines, manifest.role_of)
        if refusal:
            raise frozen.OfficialRefused(refusal)
    refusal = fitmod.eval_refusal("analyze", cfg.kind, manifest.eval_among(machines), allow_eval_machines)
    if refusal:                       # D-08: prima di leggere dati e store (il fit_key non contiene il kind)
        raise AnalysisRefused(refusal)
    segs = {}
    for m in machines:
        try:
            train, test, _ = manifest.load(m)
            segs[m] = segment_bounds(len(train), len(test), cfg.split, cfg.windows.window_size)
        except ManifestError as exc:
            failures += exc.failures
        except ValueError as exc:
            failures.append(f"{m}: {exc}")
    for m, sg in segs.items():
        for policy, levels in ((th.ROLL_QUANTILE, plan.roll_quantile), (th.ROLL_ROBUST_Z, plan.roll_robust_z)):
            for _, n_past in levels:
                try:
                    th.check_history(policy, len(sg.cal), cfg.windows.window_size, cfg.windows.step, sg.mode, n_past)
                except th.ThresholdHistoryError as exc:
                    failures.append(f"{m} {policy} n_past={n_past}: {exc}")
    if failures:
        raise AnalysisPreflightError(failures)
    return manifest, machines, segs, fitmod.plan_fits(cfg, manifest)


def _residual_names(meta: Mapping[str, Any], plan: ap.AnalysisPlan) -> Tuple[str, ...]:
    """Residui letti per un fit (tabelle ed esportazione legacy): quelli del piano (``analysis_grid.residual_names``),
    nessuno per un fit failed; mai ``es``. Entrano nell'id (D-72 B12)."""
    if meta.get("status") != "complete":
        return ()
    native = bool(meta["model"]["native_only"])
    return ag.residual_names(plan, native, None if native else tuple(meta["model"]["residual_aggs"]))


def _levels(meta: Mapping[str, Any], plan: ap.AnalysisPlan) -> "ag.ModelLevels":
    """Livelli di un fit non native: aggregazioni salvate (``meta.json``) e ``ts_agg`` ammessi dalla classe (D-74)."""
    from src.utils.schema import model_class
    return ag.model_levels(plan, tuple(meta["model"]["residual_aggs"]),
                           model_class(meta["model"]["name"]).allowed_ts_aggs)


def _legacy_names(meta: Mapping[str, Any], plan: ap.AnalysisPlan) -> Tuple[str, str]:
    """Residui dell'esportazione legacy: ``last`` per i modelli native_only, altrimenti l'aggregazione legacy."""
    agg = "last" if meta["model"]["native_only"] else plan.legacy_export.window_time_agg
    return rc.residual_name("cal", agg), rc.residual_name("test", agg)


def _identity(store: Store, cfg, plan: ap.AnalysisPlan, manifest, machines, segs, tasks):
    """Componenti dell'id e ``meta.json`` dei fit (letture senza lock ammesse da F5). Fit mancanti e segmenti o
    finestre del ``meta.json`` diversi da quelli della config sono errori bloccanti, prima di ogni scrittura."""
    metas, problems = {}, []
    for t in tasks:
        meta = store.read_meta(t.fit_key)
        if meta is None:
            problems.append(f"{t.machine} {t.model} seed={t.seed}: fit mancante nello store ({t.fit_key})")
            continue
        metas[t.fit_key] = meta
        if meta.get("status") == "complete":
            problems += _segment_problems(meta, segs[t.machine], cfg.windows.window_size, cfg.windows.step,
                                          t.fit_key)
    if problems:
        raise AnalysisPreflightError(problems)
    try:
        fits = [ap.fit_identity_from_meta(metas[t.fit_key], _residual_names(metas[t.fit_key], plan)) for t in tasks]
    except ValueError as exc:                     # campo non classificato, fit_key incoerente, ...: codice 2
        raise AnalysisPreflightError([str(exc)]) from None
    comps = ap.analysis_id_components(
        plan_sha256=ap.plan_sha256(plan), fits=fits,
        labels_versions={m: manifest.labels_version(m) for m in machines},
        manifest_sha256=ap.manifest_sha256(manifest),
        random_baseline_keys=[cfgmod.random_baseline_key(cfg, m, int(s), manifest.data_version(m))
                              for m in machines for s in cfg.seeds],
        environment=ap.analysis_environment())
    return comps, metas


def _exists_message(store: Store, cfg, aid: str) -> str:
    return (f"analisi {aid} già presente e completa in {store.analysis_dir(cfg.kind, cfg.name, aid)}: stessi ingressi "
            "e stesso codice, nessuna nuova analisi (D-72 B11)")


# ---------------------------------------------------------------- esportazione legacy
def _epochs(model: str, meta: Mapping[str, Any]) -> float:
    """``Epochs`` di ``main.py``: ``float(history["stopped_epoch"])`` se presente e non nullo, altrimenti NaN; solo
    i modelli addestrati hanno una storia."""
    if not MODEL_SCHEMAS[model].trained:
        return float("nan")
    se = (meta.get("fit_info") or {}).get("stopped_epoch")
    return float(se) if se else float("nan")


def _segment_problems(meta: Mapping[str, Any], segs, window_size: int, step: int, key: str) -> List[str]:
    """Le maschere si calcolano dalla config: i confini e le finestre del fit devono coincidere."""
    s, w = meta.get("segments") or {}, meta.get("windows") or {}
    got = (s.get("mode"), s.get("cal"), s.get("n_test"), w.get("window_size"), w.get("step"))
    exp = (segs.mode, [segs.cal.start, segs.cal.stop], segs.n_test, window_size, step)
    return [] if got == exp else [f"fit {key}: segmenti o finestre del meta.json {got} diversi dalla config {exp}"]


def _legacy_export(store: Store, cfg, plan, manifest, machines, segs_by_machine, tasks, metas, lock, out_dir: Path,
                   datasets_dir) -> Dict[str, Any]:
    from src.pipeline.legacy_export import LegacyExporter, refused_models, score_variants
    le = plan.legacy_export
    exporter = LegacyExporter(out_dir, le.threshold_percentile, le.timestamp_agg)
    w, step = cfg.windows.window_size, cfg.windows.step
    by_key = {(t.machine, t.model, t.seed): t for t in tasks}
    failed = 0
    for machine in machines:
        labels = _load_labels(manifest, machine)       # rilettura con verifica degli hash (C13)
        segs = segs_by_machine[machine]
        t_val, t_test = len(segs.cal), segs.n_test
        val_mask, test_mask = cal_mask(t_val, w, step, segs.mode), eval_mask(t_test, w, step, "primary", segs.mode)
        for seed in cfg.seeds:
            exporter.record_random(machine, int(seed), labels, t_val, t_test, val_mask, test_mask, w, step)
            for model in cfg.run_models:
                det = cfg.models[model].deterministic
                if det and seed != cfg.seeds[0]:
                    continue
                task = by_key[(machine, model, None if det else int(seed))]
                meta = metas[task.fit_key]
                if refused_models([meta["model"]["name"]]):     # difesa: il controllo preliminare lo rifiuta già
                    raise ConfigError(f"legacy_export: {meta['model']['name']} senza corrispettivo in main.py "
                                      "(registry.LEGACY_NUCLEUS, D-74, D-69)")
                if meta["status"] != "complete":
                    err = meta.get("error") or {}
                    exporter.record_failure(machine, int(seed), model, f"{err.get('type')}: {err.get('message')}")
                    failed += 1
                    continue
                names = _legacy_names(meta, plan)
                cal_res, test_res = (rc.get_residuals(store, task.fit_key, n.split(rc.SEP)[0], n.split(rc.SEP)[1],
                                                      lock=lock, data_dir=cfg.data.data_dir,
                                                      datasets_dir=datasets_dir) for n in names)
                native = bool(meta["model"]["native_only"])
                variants = score_variants(cal_res, test_res, native,
                                          meta["model"]["kwargs"].get("top_k") if native else None)
                timings = meta.get("timings") or {}
                for variant, (val_w, test_w) in variants.items():
                    exporter.record_variant(machine, model, variant, val_w, test_w, labels, w, step, val_mask,
                                            test_mask, int(seed), float(timings.get("fit_seconds", float("nan"))),
                                            float(timings.get("residual_seconds", float("nan"))),
                                            _epochs(model, meta))
        exporter.finish_machine(machine)
    exporter.finish()
    return {"dir": out_dir.name, "n_rows": exporter.n_rows, "failed_fits": failed,
            "skipped_variants": list(exporter.skipped)}


# ---------------------------------------------------------------- tabelle (6b)
CONSTANTS = {                                       # C14: registrate in analysis.json
    "robust_z_iqr_divisor": th.ROBUST_Z_IQR_DIVISOR, "robust_z_floor_rel": th.ROBUST_Z_FLOOR_REL,
    "robust_z_floor_abs": th.ROBUST_Z_FLOOR_ABS, "normalizer_iqr_to_sigma": scoring.IQR_TO_SIGMA,
    "normalizer_min_scale_ratio": scoring.FeatureErrorNormalizer().min_scale_ratio,
    "normalizer_floor_abs": scoring.NORMALIZER_FLOOR_ABS, "top5_k": ag.TOP5_K,
    "false_alarm_points": mt.POINTS_PER_DAY_LABEL,
    **dd.CONSTANTS,                                 # F10 passo 3: scaler canonico ed ε dei descrittori di D-43
}
RANDOM_MODEL = "random_baseline"


def _preproc_id(cfg) -> str:
    """Colonna ``preproc`` (V12): hash del blocco di preprocessing del fit_payload, ``[:12]``."""
    p = cfg.preprocessing
    return cfgmod.canonical_hash({"scaler_type": p.scaler_type, "min_range": p.min_range,
                                  "clip": None if p.clip is None else list(p.clip)})[:12]


def _machines_frame(rows: List[Dict[str, Any]]):
    """Righe della tabella ``machines`` → DataFrame validato (``d_eff`` nullabile: float64 con NaN)."""
    import pandas as pd
    from src.pipeline import table_schema as ts
    df = pd.DataFrame(rows, columns=list(ts.columns("machines")))
    for c in ("q_out", "trace_cov", "d_eff"):
        df[c] = df[c].astype("float64")
    return ts.validate(df, "machines")


def _tables(store: Store, cfg, plan, manifest, machines, segs, tasks, metas, lock, aid, datasets_dir):
    """Righe free / thr / fits / machines di tutte le macchine; informazioni per analysis.json."""
    free, thr, fits, mach = [], [], [], []
    scale, native_models = {}, set()
    absent: Dict[str, Dict[str, Dict[str, int]]] = {}              # modello → motivo → tabella → righe (D-74)
    w, step = cfg.windows.window_size, cfg.windows.step
    preproc = _preproc_id(cfg)
    for machine in machines:
        train, test, labels = _load_machine(manifest, machine)        # rilettura con verifica degli hash (C13)
        sg = segs[machine]
        geom = ag.Geometry(w, step, len(sg.cal), sg.n_test, sg.mode)
        base = {"analysis_id": aid, "dataset": cfg.data.dataset, "machine": machine,
                "group": manifest.group_of(machine), "machine_role": manifest.role_of(machine), "preproc": preproc,
                "split_mode": cfg.split.mode}
        # descrittori di D-43: solo train e test (mai le label), scaler canonico fittato sul segmento fit
        desc = dd.machine_descriptors(train, test, sg, w, step).as_dict()
        mach.append({k: base[k] for k in ("analysis_id", "dataset", "machine", "group", "machine_role",
                                          "split_mode")} | desc)
        del train, test
        for seed in cfg.seeds:
            ident = dict(base, model=RANDOM_MODEL, config_id=RANDOM_MODEL, seed=int(seed), deterministic=False,
                         fit_key=cfgmod.random_baseline_key(cfg, machine, int(seed), manifest.data_version(machine)))
            rows = ag.metric_rows(ident, ag.random_fit_scores(int(seed), geom, plan), labels, geom, plan)
            free += rows.free
            thr += rows.thr
            native_models.add(RANDOM_MODEL)
        for task in (t for t in tasks if t.machine == machine):
            meta = metas[task.fit_key]
            fits.append(ag.fits_row(meta))
            if meta["status"] != "complete":
                continue                                               # fit failed: solo in fits (D-44)
            native = bool(meta["model"]["native_only"])
            res = {n: rc.get_residuals(store, task.fit_key, *n.split(rc.SEP), lock=lock, data_dir=cfg.data.data_dir,
                                       datasets_dir=datasets_dir) for n in _residual_names(meta, plan)}
            levels = None if native else _levels(meta, plan)
            for reason, counts in (levels.absent.items() if levels is not None else ()):
                acc = absent.setdefault(meta["model"]["name"], {}).setdefault(reason, {"free": 0, "thr": 0})
                for t, n in counts.items():
                    acc[t] += n
            fs = ag.fit_scores(res, plan, native, meta["model"]["kwargs"].get("top_k") if native else None, geom,
                               levels=levels)
            ident = dict(base, model=meta["model"]["name"], config_id=meta["model"]["config_id"],
                         fit_key=task.fit_key, seed=int(meta["seed"]["set_seed_value"]),
                         deterministic=bool(meta["model"]["deterministic"]))
            rows = ag.metric_rows(ident, fs, labels, geom, plan)
            free += rows.free
            thr += rows.thr
            if native:
                native_models.add(meta["model"]["name"])
            if fs.scale_counts:
                scale[task.fit_key] = {f"{wa}/{no}": c for (wa, no), c in sorted(fs.scale_counts.items())}
    frames = {"free": ag.to_frame(free, "free"), "thr": ag.to_frame(thr, "thr"), "fits": ag.to_frame(fits, "fits"),
              "machines": _machines_frame(mach)}
    reasons = {t: dict(sorted(Counter(frames[t]["nan_reason"].dropna()).items())) for t in ("free", "thr")}
    info = {"rows": {t: int(len(df)) for t, df in frames.items()}, "nan_reasons": reasons,
            "native_models": sorted(native_models), "scale_counts": scale, "constants": dict(CONSTANTS),
            "failed_fits": int((frames["fits"]["status"] == "failed").sum()),
            "absent_rows": {m: {r: dict(c) for r, c in sorted(rs.items())} for m, rs in sorted(absent.items())}}
    return frames, info


# ---------------------------------------------------------------- esecuzione
def run_analysis(spec: Union[Mapping[str, Any], str, Path], plan: Union[Mapping[str, Any], str, Path],
                 datasets_dir: Union[str, Path], repo_root: Union[str, Path],
                 allow_eval_machines: bool = False) -> AnalysisReport:
    """Valida esperimento e piano (prima di ogni lettura dello store), poi esegue l'analisi (vedi docstring).
    ``allow_eval_machines`` (flag di CLI ``--allow-eval-machines``, nota su D-08): ammette le macchine di valutazione
    in un esperimento esplorativo; se attivo si registra in ``run.json`` e nella nota del registro, mai in
    ``analysis.json`` (uscita dell'analisi; le righe hanno già ``machine_role``)."""
    cfg = frozen.stage_config(spec, repo_root)
    return _run(cfg, _plan(plan), datasets_dir, repo_root, allow_eval_machines)


def _run(cfg, plan: ap.AnalysisPlan, datasets_dir, repo_root, allow_eval_machines: bool = False) -> AnalysisReport:
    manifest, machines, segs, tasks = _preflight(cfg, plan, datasets_dir, allow_eval_machines, repo_root)
    eval_info = None
    if allow_eval_machines:
        eval_info = {fitmod.ALLOW_EVAL_KEY: True, "eval_machines": list(manifest.eval_among(machines))}
        _log.warning("%s: macchine di valutazione ammesse in un esperimento %s: %s", fitmod.ALLOW_EVAL_FLAG,
                     cfg.kind, eval_info["eval_machines"])
    store = Store(cfg.store_root)
    official = cfg.kind == "official"
    if official:                      # C3: solo fit prodotti da run official (nota su D-70), prima di ogni scrittura
        fitmod.foreign_fits_refusal("analyze", store, [t.fit_key for t in tasks])
    comps0, _ = _identity(store, cfg, plan, manifest, machines, segs, tasks)
    aid0 = ap.analysis_id(comps0)
    if store.analysis_complete(cfg.kind, cfg.name, aid0):
        raise AnalysisExists(_exists_message(store, cfg, aid0))
    run_id = new_run_id()
    with store.lock(run_id) as lock:
        if official:                  # riletti sotto il lock, come l'identità
            fitmod.foreign_fits_refusal("analyze", store, [t.fit_key for t in tasks])
        comps, metas = _identity(store, cfg, plan, manifest, machines, segs, tasks)  # sotto lock: id definitivo
        aid = ap.analysis_id(comps)
        if store.analysis_complete(cfg.kind, cfg.name, aid):
            raise AnalysisExists(_exists_message(store, cfg, aid))
        psha = ap.plan_sha256(plan)
        run = store.begin_run(kind=cfg.kind, experiment=cfg.name, stage=STAGE,
                              config_sha256=cfgmod.config_sha256(cfg), repo_root=repo_root, plan_sha256=psha,
                              run_id=run_id,
                              note="" if eval_info is None else fitmod.eval_note(eval_info["eval_machines"]))
        setup_run_logging(run.run_dir)
        try:
            threads = provenance.thread_info()           # nota del 2026-12-01 su D-72: fuori dall'analysis_id
            _log.info("%s %s", THREADS_LOG_PREFIX, json.dumps(threads, sort_keys=True))
            dest, legacy, info = _execute(store, cfg, plan, manifest, machines, segs, tasks, metas, lock, run, comps,
                                          aid, psha, datasets_dir)
            recorded = _record_run(store, run, aid, dest, eval_info, threads)
        finally:
            close_run_logging(run.run_dir)
    _log.info("analisi %s: righe free %d, thr %d, fits %d (failed %d), machines %d; legacy %s", aid,
              info["rows"]["free"], info["rows"]["thr"], info["rows"]["fits"], info["failed_fits"],
              info["rows"]["machines"],
              "no" if legacy is None else legacy["n_rows"])
    counts = {"free": info["rows"]["free"], "thr": info["rows"]["thr"], "fits": info["rows"]["fits"],
              "machines": info["rows"]["machines"], "failed_fits": info["failed_fits"],
              "nan_rows": sum(sum(c.values()) for c in info["nan_reasons"].values()),
              "legacy_rows": 0 if legacy is None else legacy["n_rows"],
              "skipped_variants": 0 if legacy is None else len(legacy["skipped_variants"])}
    return AnalysisReport(run.run_id, run.run_dir, aid, dest, counts, recorded, info["nan_reasons"])


def _record_run(store: Store, run, aid: str, dest: Path, eval_info: Optional[Dict[str, Any]] = None,
                threads: Optional[Dict[str, Any]] = None) -> bool:
    """Dopo la pubblicazione l'analisi è completa (V13): ``run.json`` e registro sono solo il resoconto del run. Un
    loro errore è un avviso (``status`` segnalerà l'incongruenza, passo 7), mai un fallimento dell'analisi.
    ``eval_info``: flag ``--allow-eval-machines`` e macchine eval (nota su D-08), solo se il flag è attivo.
    ``threads``: ``provenance.thread_info()`` letto all'avvio del run (chiave ``threads``, nota del 2026-12-01 su
    D-72); mai in ``analysis.json``, che è un'uscita confrontata dai golden."""
    try:
        doc = {"run_id": run.run_id, "stage": STAGE, "analysis_id": aid,
               "analysis_dir": dest.relative_to(store.root).as_posix(), **(eval_info or {}),
               **({} if threads is None else {THREADS_KEY: threads})}
        (run.run_dir / RUN_JSON).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        store.finish_run(run, "completed", note=f"analysis_id {aid}")
        return True
    except Exception as exc:
        _log.warning("analisi %s pubblicata e completa in %s, ma run.json o il registro del run %s non sono stati "
                     "aggiornati (%s: %s): status segnalerà l'incongruenza", aid, dest, run.run_id,
                     type(exc).__name__, exc)
        return False


def _execute(store: Store, cfg, plan, manifest, machines, segs, tasks, metas, lock, run, comps, aid, psha,
             datasets_dir):
    """Dalla cartella temporanea alla pubblicazione; un errore chiude il run ``failed`` (``interrupted``)."""
    from src.pipeline.legacy_export import LEGACY_DIR
    try:
        tmp = store.new_analysis_tmp(run)
        frames, info = _tables(store, cfg, plan, manifest, machines, segs, tasks, metas, lock, aid, datasets_dir)
        for table, df in frames.items():
            store.write_table(run, table, df, dest_dir=tmp)
        legacy = None
        if plan.legacy_export is not None:
            legacy = _legacy_export(store, cfg, plan, manifest, machines, segs, tasks, metas, lock,
                                    tmp / LEGACY_DIR, datasets_dir)
        doc = {
            "analysis_format": ANALYSIS_FORMAT, "analysis_id": aid, "analysis_code_version": ap.ANALYSIS_CODE_VERSION,
            "components": comps, "plan": plan.to_dict(), "plan_sha256": psha,
            "experiment": cfg.name, "kind": cfg.kind, "run_id": run.run_id,
            "git": {"commit": run.git.get("commit"), "dirty": run.git.get("dirty")},
            "created_utc": provenance.utc_now(),
            "outputs": {"tables": info["rows"], "legacy_export": legacy},
            "nan_reasons": info["nan_reasons"], "native_models": info["native_models"],
            "scale_counts": info["scale_counts"], "constants": info["constants"],
            "failed_fits": info["failed_fits"], "absent_rows": info["absent_rows"],
        }
        store.write_analysis_file(tmp, ANALYSIS_JSON,
                                  (json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        dest = store.publish_analysis(run, tmp, aid, lock)
    except BaseException as exc:
        store.finish_run(run, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    return dest, legacy, info
