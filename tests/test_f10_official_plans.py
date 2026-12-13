"""
F10 passo 8c: piani ufficiali generati (``src/tuning/official_plans.py``, ``scripts/make_official_plans.py``):
``configs/analysis/official.yaml`` (piano di analisi, D-42) e ``configs/stats/official.yaml`` (piano statistico, D-42,
D-78), derivati da ``configs/tuning/selected.yaml``, ``configs/analysis/tuning.yaml``, ``configs/tuning/grid.yaml``,
dalle config ufficiali risolte e da costanti con il loro ID di decisione (criterio L1 del passo 7).

Controlli 1–13 del piano del passo 8 (§3), più i requisiti dell'utente per 8c:
  * (R1) il generatore legge solo file di configurazione: mai ``dataset/``, ``store*/``, ``results/``;
  * (R2, L2 esteso) le terne di ``selected.yaml`` in rq2, nei blocchi di RQ1a, nella mappa c0 di RQ1b (``input_norm``
    compreso: la regola 3 del validatore copre solo i modelli di rq2), in RQ4 e nella concordanza tra metriche;
  * (R3) ``stats.name`` = ``official_stats``; ``inputs`` con ``config_sha256`` e ``plan_sha256`` dei due esperimenti
    uguali a quelli dei file generati;
  * (R4) registro dei file congelati invariato; dal passo 9c fissato nello stato di 9c (code e config scritti, piani
    nulli, complete false: deviazione dichiarata), dal passo 9d nello stato di 9d (piano di analisi e plan_sha256 su
    entrambe le voci, piano statistico nullo, complete false: deviazione dichiarata), dal passo 9e nello stato finale
    (piano statistico registrato, complete true: deviazione dichiarata, ``check_registry_at_9e``).
I valori attesi sono trascritti qui dalle voci (D-36, D-37, D-42, D-44, D-78) come doppio controllo delle costanti del
generatore. Ogni controllo sui file veri ha la sua prova di difetto. Sola lettura di config: nessun dato né store.
"""

import copy
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.stats import plan as sp
from src.tuning import grid as tg
from src.tuning import official as off
from src.tuning import official_plans as op
from src.tuning import selection as sel
from src.tuning import split_variant as sv
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from src.utils.config import load_yaml_strict
from src.utils.schema import ConfigError

ROOT = Path(__file__).resolve().parents[1]
AN_REL, ST_REL = "configs/analysis/official.yaml", "configs/stats/official.yaml"
ODIR_REL = "configs/experiments/official"
EXPERIMENTS = {"official": "official.yaml", "official_tau0": "official_tau0.yaml"}

# trascritti dalle voci (doppio controllo delle costanti del generatore)
COMPARED = ("pca", "conv_autoencoder", "lstm_autoencoder", "lstm_forecaster", "rolling_zscore", "input_norm")  # D-42
BASELINES = ("pca_pointwise", "conv_autoencoder_untrained", "lstm_autoencoder_untrained")    # D-37, D-69, D-42
FAMILY = ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster")                         # D-36, m = 3
STATIC98 = {"policy": "static_pct", "level": 98.0}                                           # D-42 (b), D-50
ORACLE = {"policy": "oracle"}
ROLLING = [(lv, n) for lv in (99.0, 99.5) for n in (720, 1440)]                              # D-42 (c)
DESIGN_THRESHOLDS = ([{"policy": "static_pct", "level": lv} for lv in (98.0, 99.0, 99.5)]
                     + [{"policy": p, "level": lv, "n_past": n} for p in ("roll_quantile", "roll_robust_z")
                        for lv, n in ROLLING])                                               # 3 statiche + 8 mobili
EXCLUSIONS_D44 = {
    "failed_fit": "exclude_fit", "nonfinite_loss": "exclude_fit", "nonfinite_cal": "exclude_fit",
    "nonfinite_test": "keep",
    "nan_rows": {"nonfinite_residual_cal": "exclude_fit", "nonfinite_residual_test": "exclude_fit",
                 "nonfinite_residual_test_ctx_head": "exclude_machine_pair",
                 "region_without_both_classes": "exclude_machine_pair", "projection_nan_cal": "error",
                 "projection_nan_test": "error", "nonfinite_score": "error"},
    "min_events": {"n": 1, "action": "exclude_machine_pair"},
    "exclude_fit_sensitivity": True,
}
RQ1A_BLOCKS = {f"{g}_{m}": (g, t, m) for g in ("a", "b")
               for t, m in (("free", "ap_norm"), ("free", "roc_auc"), ("free", "vus_pr"), ("thr", "f1"))}
RQ1B_BLOCKS = {f"{g}_{m}": (g, t, m) for g in ("b1", "b2", "n") for t, m in (("free", "ap_norm"), ("thr", "f1"))}


# ------------------------------------------------------------------ fixture (sola lettura)
@pytest.fixture(scope="module")
def selected():
    return sv.load_selected()


@pytest.fixture(scope="module")
def cfgs():
    return {n: frozen.load_experiment(ROOT, ROOT / ODIR_REL / f) for n, f in EXPERIMENTS.items()}


@pytest.fixture(scope="module")
def aplan():
    return ap.load_analysis_plan(ROOT / AN_REL)


@pytest.fixture(scope="module")
def splan():
    return sp.load_stats_plan(ROOT / ST_REL)


@pytest.fixture(scope="module")
def data(splan):
    return splan.to_dict()


@pytest.fixture(scope="module")
def cid(cfgs):
    c = cfgs["official"]
    return {m: cfgmod.config_id(c.models[m]) for m in c.run_models}


def scored(m, selected, cid):
    return {"model": m, "config_id": cid[m], **dict(zip(sp.SCORING_KEYS, selected.scoring(m)))}


def ref(m, cid):
    return {"model": m, "config_id": cid[m]}


def _canon(items):
    return sorted(cfgmod.canonical_json(x) for x in items)


def _block(data, sec, name):
    return next(b for b in data[sec]["blocks"] if b["name"] == name)


# ------------------------------------------------------------------ controlli (file veri e copie alterate)
def check_selected_ternas(data, selected):
    """(L2 esteso) Ogni modello con terna nel piano ha la terna di selected.yaml: rq2 (riferimento, famiglia,
    baseline), blocchi di RQ1a, mappa c0 di ogni blocco di RQ1b, RQ4, concordanza tra metriche."""
    want = {m: dict(zip(sp.SCORING_KEYS, selected.scoring(m))) for m in COMPARED + BASELINES}
    seen = []

    def check(entries, where):
        for e in entries:
            got = {k: e[k] for k in sp.SCORING_KEYS}
            assert got == want[e["model"]], (where, e["model"], got, want[e["model"]])
            seen.append((where, e["model"]))
    rq2 = data["rq2"]
    check([rq2["reference"]] + rq2["family"] + rq2["baselines"], "rq2")
    for b in data["rq1a"]["blocks"]:
        check(b["models"] + [b["delta_reference"]], f"rq1a.{b['name']}")
    for b in data["rq1b"]["blocks"]:
        tau = b["tau_reference"]
        if tau is not None:
            assert sp.is_scoring_map(tau["scoring"]), b["name"]
            assert sorted(e["model"] for e in tau["scoring"]) == sorted(m["model"] for m in b["models"])
            check(tau["scoring"], f"rq1b.{b['name']}.c0")
    check(data["rq4"]["models"], "rq4")
    conc = data["rq1a"]["metric_concordance"]
    check(conc["models"] + [conc["reference"]], "concordance")
    return seen


def check_levels_in_analysis(data, aplan):
    """(8) Ogni livello letto dal piano statistico esiste nel piano di analisi (P6 anticipato, senza run)."""
    scen, tsa = set(aplan.scenarios), set(aplan.ts_aggs)

    def thr_ok(t, where):
        if t["policy"] == "static_pct":
            assert t["level"] in aplan.static_pct, where
        elif t["policy"] == "oracle":
            assert aplan.oracle, where
        else:
            assert (t["level"], t["n_past"]) in getattr(aplan, t["policy"]), where

    def terna_ok(e, where):
        combo = tuple(e[k] for k in sp.SCORING_KEYS)
        assert combo in tg.scoring_combos(aplan, e["model"]), (where, e["model"], combo)
    for d in data["descriptive"]:
        assert d["scenario"] in scen and d["ts_agg"] in tsa, d
        if d["threshold"] is not None:
            thr_ok(d["threshold"], "descriptive")
    for k in ("scenario", "ts_agg"):                                   # c0 di RQ2, RQ1b, RQ4, concordanza
        for fx in sp.FIXED.values():
            assert fx[k] in (scen if k == "scenario" else tsa)
    rq2 = data["rq2"]
    for e in [rq2["reference"]] + rq2["family"] + rq2["baselines"]:
        terna_ok(e, "rq2")
    for b in data["rq1a"]["blocks"]:
        assert set(b["factors"]["scenario"]) <= scen and set(b["factors"]["ts_agg"]) <= tsa, b["name"]
        for e in b["models"]:
            terna_ok(e, b["name"])
        for t in b["factors"].get("threshold", []):
            thr_ok(t, b["name"])
            if True in b["factors"]["pa"]:
                assert t["policy"] in aplan.pa, (b["name"], t)
    for b in data["rq1b"]["blocks"]:
        for t in b["factors"].get("threshold", []):
            thr_ok(t, b["name"])
        for lv in b["factors"].get("scoring", []):
            for m in b["models"]:
                if lv["window_time_agg"] in sp.model_window_time_aggs(m["model"]):
                    terna_ok({"model": m["model"], **lv}, b["name"])
        assert set(b["factors"]["preproc"]) == {i["experiment"] for i in data["inputs"]}
    for t in data["rq4"]["thresholds"]:
        thr_ok(t, "rq4")
    for e in data["rq4"]["models"]:
        terna_ok(e, "rq4")
    conc = data["rq1a"]["metric_concordance"]
    thr_ok(conc["threshold"], "concordance")
    for e in conc["models"]:
        terna_ok(e, "concordance")


def declared_pairs(data):
    out = {sp._pair(b) for b in data["descriptive_baselines"]}
    rq2 = data["rq2"]
    out |= {sp._pair(m) for m in [rq2["reference"]] + rq2["family"] + rq2["baselines"]}
    for sec in ("rq1a", "rq1b"):
        for b in data[sec]["blocks"]:
            out |= {sp._pair(m) for m in b["models"]}
    out |= {sp._pair(m) for m in data["rq4"]["models"]}
    out |= {sp._pair(m) for m in data["rq1a"]["metric_concordance"]["models"]}
    return out


def check_inputs_hashes(data, root):
    """(10, R3) inputs = config_sha256 delle config ufficiali risolte e plan_sha256 del piano di analisi generato."""
    psha = ap.plan_sha256(ap.load_analysis_plan(root / AN_REL))
    want = [{"experiment": n, "config_sha256": cfgmod.config_sha256(frozen.load_experiment(root, root / ODIR_REL / f)),
             "plan_sha256": psha} for n, f in sorted(EXPERIMENTS.items())]
    assert data["inputs"] == want


def expected_registry_at_9e(root):
    """Registro atteso dopo il passo 9e (stato finale): impronta del codice del repository vero (una copia di
    configs/ non è un repository git), le due config con config_sha256 ricalcolato da ``root``, lo stesso piano di
    analisi su entrambe le voci e il piano statistico, con plan_sha256 e stats_plan_sha256 ricalcolati dai file di
    ``root`` (non letti dal registro), complete true."""
    psha = ap.plan_sha256(ap.load_analysis_plan(root / AN_REL))
    ssha = sp.stats_plan_sha256(sp.load_stats_plan(root / ST_REL))
    return {"format": 2, "complete": True, "code": frozen.code_fingerprint(ROOT).as_dict(),
            "experiments": [{"name": n, "config": f"{ODIR_REL}/{f}",
                             "config_sha256": cfgmod.config_sha256(frozen.load_experiment(root, root / ODIR_REL / f)),
                             "analysis_plan": AN_REL, "plan_sha256": psha} for n, f in EXPERIMENTS.items()],
            "stats_plan": {"path": ST_REL, "stats_plan_sha256": ssha}}


def check_registry_at_9e(root):
    """(12, R4; deviazioni dichiarate ai passi 9c, 9d e 9e) Stato completo del registro dei file congelati dopo 9e: è
    l'unico controllo dello stato intero (test_f10_official_configs.py confronta solo name, config e config_sha256)."""
    frozen.load_registry(root)
    assert load_yaml_strict(frozen.registry_path(root)) == expected_registry_at_9e(root)


# ------------------------------------------------------------------ 1. file = uscita del generatore
def test_files_equal_generator_output():
    files = op.generate()
    assert set(files) == {AN_REL, ST_REL}
    for rel, text in files.items():
        assert (ROOT / rel).read_text(encoding="utf-8") == text, rel


def test_headers_declare_sources_and_constants(selected):
    for rel in (AN_REL, ST_REL):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert text.startswith("# GENERATO da scripts/make_official_plans.py"), rel
        for src in ("configs/tuning/selected.yaml", "configs/analysis/tuning.yaml", "configs/tuning/grid.yaml"):
            assert src in text and sv.text_sha256(ROOT / src) in text, (rel, src)
        for ref_id in ("D-42",):
            assert ref_id in text, rel
        assert str(ROOT) not in text                                   # nessun percorso assoluto
    st = (ROOT / ST_REL).read_text(encoding="utf-8")
    for ref_id in ("D-30", "D-36", "D-37", "D-43", "D-44", "D-76", "D-78"):
        assert ref_id in st, ref_id
    for f in EXPERIMENTS.values():
        assert f"{ODIR_REL}/{f}" in st and sv.text_sha256(ROOT / ODIR_REL / f) in st


# ------------------------------------------------------------------ 2. piano di analisi (D-42)
def test_analysis_plan_levels_d42(aplan):
    tuning = ap.load_analysis_plan(ROOT / "configs" / "analysis" / "tuning.yaml")
    assert aplan.scenarios == ("primary", "test_context")
    assert aplan.window_time_aggs == tuning.window_time_aggs == ("last", "mean")
    assert aplan.scorings == tuning.scorings and len(aplan.scorings) == 7
    assert set(aplan.scorings) == set(tg.load_grid().tie_break["scorings"])
    assert set(aplan.ts_aggs) == {"last", "mean", "max"}
    assert aplan.static_pct == (98.0, 99.0, 99.5)
    assert aplan.roll_quantile == aplan.roll_robust_z == tuple(sorted(ROLLING))
    assert aplan.oracle is True and aplan.pa == ("oracle", "static_pct")
    assert aplan.legacy_export is None


def test_analysis_plan_fits_both_experiments(aplan, cfgs):
    for c in cfgs.values():
        ap.check_plan_for_experiment(aplan, c)                         # test_context: split3 e step 1 (D-60)
        assert c.split.mode == "split3" and c.windows.step == 1


# ------------------------------------------------------------------ 3. piano statistico (R3)
def test_stats_plan_valid_official(splan, data):
    assert splan.kind == "official" and splan.machine_role == "eval"
    assert splan.name == "official_stats" != "official"
    assert splan.primary_experiment == "official"
    assert [i["experiment"] for i in data["inputs"]] == ["official", "official_tau0"]
    assert splan.m == 3 and splan.ci_level == pytest.approx(1 - 0.05 / 3)


# ------------------------------------------------------------------ 4. L2: terne selezionate nella griglia
def test_grid_contains_selected_terna_of_all_nine_models(aplan, selected, cfgs):
    models = list(cfgs["official"].run_models)
    assert sorted(models) == sorted(COMPARED + BASELINES)
    for m in models:
        assert tuple(selected.scoring(m)) in tg.scoring_combos(aplan, m), m


# ------------------------------------------------------------------ 5–6. L2 esteso (R2)
def test_selected_ternas_everywhere(data, selected):
    seen = check_selected_ternas(data, selected)
    where = {w.split(".")[0] for w, _ in seen}
    assert where == {"rq2", "rq1a", "rq1b", "rq4", "concordance"}
    assert ("rq1b.b1_ap_norm.c0", "input_norm") in seen               # fuori da rq2: la regola 3 non lo copre
    assert ("concordance", "input_norm") in seen and ("concordance", "rolling_zscore") in seen


def test_rq1b_c0_map_equals_selected_for_all_models(data, selected, cid):
    for name, (g, table, metric) in RQ1B_BLOCKS.items():
        b = _block(data, "rq1b", name)
        if g == "n":
            assert b["tau_reference"] is None and b["delta_reference"] is None
            continue
        models = [m["model"] for m in b["models"]]
        assert _canon(b["tau_reference"]["scoring"]) == _canon(scored(m, selected, cid) for m in models), name
        assert b["tau_reference"]["preproc"] == "official"
        if table == "thr":
            assert b["tau_reference"]["threshold"] == STATIC98


# ------------------------------------------------------------------ 7. ruoli (D-36, D-37, D-42, D-69)
def test_roles_reference_family_baselines(data, selected, cid):
    rq2 = data["rq2"]
    assert rq2["reference"] == scored("pca", selected, cid)
    assert _canon(rq2["family"]) == _canon(scored(m, selected, cid) for m in FAMILY)
    assert _canon(rq2["baselines"]) == _canon(scored(m, selected, cid) for m in BASELINES)
    assert _canon(data["descriptive_baselines"]) == _canon(ref(m, cid) for m in BASELINES)
    assert _canon(data["rq4"]["models"]) == _canon(scored(m, selected, cid) for m in COMPARED)
    for sec in ("rq1a", "rq1b"):
        for b in data[sec]["blocks"]:
            assert {m["model"] for m in b["models"]} <= set(COMPARED), b["name"]
            if b["delta_reference"] is not None:
                assert b["delta_reference"]["model"] == "pca", b["name"]


# ------------------------------------------------------------------ blocchi (D-42 (e)–(g))
def test_rq1a_blocks_d42(data, selected, cid):
    assert data["rq1a"]["eta2_principal"] == "without_machine"
    assert {b["name"] for b in data["rq1a"]["blocks"]} == set(RQ1A_BLOCKS)
    a_models = [m for m in COMPARED if m != "lstm_forecaster"]
    for name, (g, table, metric) in RQ1A_BLOCKS.items():
        b = _block(data, "rq1a", name)
        assert (b["table"], b["metric"]) == (table, metric)
        want_models = a_models if g == "a" else list(COMPARED)
        assert _canon(b["models"]) == _canon(scored(m, selected, cid) for m in want_models), name
        f = b["factors"]
        assert sorted(f["ts_agg"]) == (["last", "max", "mean"] if g == "a" else ["last"]), name
        assert sorted(f["scenario"]) == ["primary", "test_context"]
        tau = {"ts_agg": "last", "scenario": "primary"}
        if table == "thr":
            assert _canon(f["threshold"]) == _canon([STATIC98, ORACLE]) and sorted(f["pa"]) == [False, True]
            tau.update(threshold=STATIC98, pa=False)
        else:
            assert set(f) == {"ts_agg", "scenario"}
        assert b["tau_reference"] == tau, name
        assert b["delta_reference"] == scored("pca", selected, cid)


def test_rq1b_blocks_d42(data, cid, aplan):
    assert data["rq1b"]["eta2_principal"] == "without_machine"
    assert {b["name"] for b in data["rq1b"]["blocks"]} == set(RQ1B_BLOCKS)
    terne = [{"window_time_agg": w, "sensor_agg": s, "normalizer": n} for w in ("last", "mean")
             for s, n in aplan.scorings]
    groups = {"b1": ["pca", "conv_autoencoder", "lstm_autoencoder", "input_norm"],
              "b2": ["pca", "conv_autoencoder", "lstm_autoencoder", "input_norm", "lstm_forecaster"],
              "n": ["rolling_zscore"]}
    for name, (g, table, metric) in RQ1B_BLOCKS.items():
        b = _block(data, "rq1b", name)
        assert (b["table"], b["metric"]) == (table, metric)
        assert _canon(b["models"]) == _canon(ref(m, cid) for m in groups[g]), name
        f = b["factors"]
        assert f["preproc"] == ["official", "official_tau0"]
        if g == "n":
            assert "scoring" not in f
        else:
            want = terne if g == "b1" else [t for t in terne if t["window_time_agg"] == "last"]
            assert _canon(f["scoring"]) == _canon(want) and len(want) == (14 if g == "b1" else 7)
            assert b["delta_reference"] == ref("pca", cid)
        if table == "thr":
            assert _canon(f["threshold"]) == _canon(DESIGN_THRESHOLDS) and len(f["threshold"]) == 11
        else:
            assert "threshold" not in f


def test_rq4_d42(data):
    rq4 = data["rq4"]
    assert rq4["eta2_principal"] == "without_machine" and rq4["metrics"] == ["f1"]
    assert sorted(rq4["descriptive_metrics"]) == sorted(["fpr", "precision", "recall", "false_alarms_per_1440",
                                                          "event_recall", "detection_delay"])
    assert _canon(rq4["thresholds"]) == _canon(DESIGN_THRESHOLDS) and rq4["offset_indicator"] is True


# ------------------------------------------------------------------ D-78 e D-43
def test_rq2_rq3_descriptive_d78(data):
    rq2 = data["rq2"]
    assert (rq2["metric"], rq2["delta"], rq2["delta_sensitivity"], rq2["alpha"]) == ("ap_norm", 0.05, [0.02, 0.1],
                                                                                     0.05)
    assert rq2["ci"] == {"method": "stratified_bootstrap_t", "n_boot": 10_000, "seed": 20261209}
    assert rq2["sign_flip"] is True and rq2["random_baseline"] is True and rq2["min_machines_per_group"] == 5
    rq3 = data["rq3"]
    assert rq3 == {"descriptors": sorted(["prevalence", "n_events", "q_out", "d_eff"]), "alpha": 0.05,
                   "statistic": "within_group", "min_machines_per_group": 5,
                   "ci": {"method": "fisher_bonett_wright"}}
    want = ([{"table": "free", "metric": m, "scenario": "primary", "ts_agg": "last", "threshold": None}
             for m in ("ap_norm", "roc_auc", "vus_pr", "ap")]
            + [{"table": "thr", "metric": m, "scenario": "primary", "ts_agg": "last", "threshold": STATIC98}
               for m in ("f1", "event_recall", "detection_delay")])
    assert _canon(data["descriptive"]) == _canon(want)


def test_metric_concordance_d78(data, selected, cid):
    conc = data["rq1a"]["metric_concordance"]
    assert conc["metrics"] == sorted(["ap_norm", "roc_auc", "vus_pr", "f1"])
    assert conc["threshold"] == STATIC98
    assert _canon(conc["models"]) == _canon(scored(m, selected, cid) for m in COMPARED)
    assert conc["reference"] == scored("pca", selected, cid)


# ------------------------------------------------------------------ 8–11
def test_levels_read_exist_in_analysis_plan(data, aplan):
    check_levels_in_analysis(data, aplan)


def test_every_model_of_both_configs_is_declared(data, cfgs):
    for c in cfgs.values():
        assert declared_pairs(data) == {(m, cfgmod.config_id(c.models[m])) for m in c.run_models}, c.name
    a, b = cfgs.values()
    assert a.run_models == b.run_models
    assert all(cfgmod.config_id(a.models[m]) == cfgmod.config_id(b.models[m]) for m in a.run_models)


def test_inputs_hashes_match_generated_files(data):
    check_inputs_hashes(data, ROOT)


def test_plans_pass_verify_files_with_an_in_memory_registry(data, splan):
    exps = tuple(frozen.FrozenExperiment(i["experiment"], f"{ODIR_REL}/{EXPERIMENTS[i['experiment']]}",
                                         i["config_sha256"], AN_REL, i["plan_sha256"]) for i in data["inputs"])
    reg = frozen.FrozenRegistry(complete=False, experiments=exps,
                                stats_plan=frozen.FrozenStatsPlan(ST_REL, sp.stats_plan_sha256(splan)))
    frozen.verify_files(ROOT, reg)


def test_exclusions_equal_d44_table(data):
    assert data["exclusions"] == EXCLUSIONS_D44


# ------------------------------------------------------------------ 12. registro (R4, stato del passo 9e)
def test_registry_at_9e():
    check_registry_at_9e(ROOT)


# ------------------------------------------------------------------ R1: solo file di configurazione
def _copy_configs(dst):
    """Copia della sola cartella configs/ (nessun dataset/, store*/, results/)."""
    shutil.copytree(ROOT / "configs", dst / "configs")
    return dst


# Processo figlio: l'hook di audit non si può rimuovere, quindi vive solo lì e non resta attivo nel resto della suite.
_AUDIT_CHILD = """
import json, os, sys
from pathlib import Path
from src.tuning import official_plans as op
opened = []
def _audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        opened.append(str(Path(os.fsdecode(args[0])).resolve()))
if len(sys.argv) > 2:                                                   # solo per la prova di difetto
    _orig, _extra = op.load_sources, Path(sys.argv[2])
    def _leaky(root):
        _extra.read_bytes()
        return _orig(root)
    op.load_sources = _leaky
sys.addaudithook(_audit)
files = op.generate(Path(sys.argv[1]))
opened = list(opened)
json.dump({"files": files, "opened": opened, "prefixes": [sys.prefix, sys.base_prefix]}, sys.stdout)
"""


def _run_audited(root, extra=None):
    """Esegue ``op.generate(root)`` nel processo figlio; ``extra`` = file letto in più (prova di difetto)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    args = [sys.executable, "-c", _AUDIT_CHILD, str(root)] + ([str(extra)] if extra else [])
    proc = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def check_reads_only_configs(out, root):
    opened = [Path(p) for p in out["opened"]]
    forbidden = [p for p in opened for base in (ROOT, root)
                 if p.is_relative_to(base) and p.relative_to(base).parts[:1]
                 and (p.relative_to(base).parts[0] in ("dataset", "results")
                      or p.relative_to(base).parts[0].startswith("store"))]
    assert forbidden == []
    # Nel figlio gli import pigri aprono anche file dell'interprete (metadati dei pacchetti, python3xx.zip): ammessi
    # solo sotto i prefissi dell'interprete; nient'altro fuori dal repository e dalla copia.
    prefixes = [Path(p).resolve() for p in out["prefixes"]]
    outside = [p for p in opened if not any(p.is_relative_to(b) for b in (ROOT, root, *prefixes))]
    assert outside == [], outside
    data_files = [p for p in opened if any(p.is_relative_to(b) for b in (ROOT, root))
                  and p.suffix not in (".py", ".pyc", ".pyd", ".dll", ".so")]
    assert data_files and all(p.is_relative_to(root / "configs") for p in data_files), data_files


def test_generator_reads_only_configs(tmp_path):
    root = _copy_configs(tmp_path)
    assert not any((root / d).exists() for d in ("dataset", "store", "store_official", "results"))
    out = _run_audited(root)
    assert out["files"] == op.generate()                               # stessa uscita dalla copia
    check_reads_only_configs(out, root)


@pytest.mark.parametrize("rel", ["dataset/ServerMachineDataset/train/machine-1-1.txt",
                                 "store_official/fits/x/meta.json"])
def test_defect_generator_reading_data_is_detected(tmp_path, rel):
    """File finto nella copia (mai i dati veri): il generatore lo legge, il controllo R1 deve fallire."""
    root = _copy_configs(tmp_path)
    extra = root / rel
    extra.parent.mkdir(parents=True)
    extra.write_text("0\n", encoding="utf-8")
    out = _run_audited(root, extra)
    assert out["files"] == op.generate()
    with pytest.raises(AssertionError):
        check_reads_only_configs(out, root)


# ------------------------------------------------------------------ 13. prove di difetto
def _write(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_defect_selected_terna_changed_is_detected(data, selected):
    alt = copy.deepcopy(selected.selected)
    alt["input_norm"]["scoring"] = {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "std"}
    src = op.load_sources()
    plans = op.build_plans(dataclasses.replace(src, selected=dataclasses.replace(selected, selected=alt)))
    with pytest.raises(AssertionError):
        check_selected_ternas(plans["stats"], selected)               # piano rigenerato ≠ selected.yaml vero
    assert plans["stats"] != data


def test_defect_selected_changed_on_disk_is_refused(tmp_path):
    root = _copy_configs(tmp_path)
    raw = load_yaml_strict(root / "configs" / "tuning" / "selected.yaml")
    raw["selected"]["input_norm"]["scoring"] = {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "std"}
    _write(root / "configs" / "tuning" / "selected.yaml", raw)
    with pytest.raises(ConfigError, match="make_official_experiments"):  # config ufficiali non più derivate
        op.generate(root)


@pytest.mark.parametrize("field", ["c0", "concordance", "rq4"])
def test_defect_terna_outside_rq2_is_detected(data, selected, field):
    """La regola 3 del validatore copre solo i modelli di rq2: input_norm con un'altra terna passa il validatore ma
    non il controllo contro selected.yaml."""
    alt = copy.deepcopy(data)
    other = {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "std"}
    if field == "c0":
        entries = _block(alt, "rq1b", "b1_ap_norm")["tau_reference"]["scoring"]
    elif field == "concordance":
        entries = alt["rq1a"]["metric_concordance"]["models"]
    else:
        entries = alt["rq4"]["models"]
    next(e for e in entries if e["model"] == "input_norm").update(other)
    sp.validate_stats_plan(copy.deepcopy(alt))
    with pytest.raises(AssertionError):
        check_selected_ternas(alt, selected)


def test_defect_scoring_pair_removed_from_tuning_plan(tmp_path):
    root = _copy_configs(tmp_path)
    p = root / "configs" / "analysis" / "tuning.yaml"
    raw = load_yaml_strict(p)
    raw["scorings"] = [s for s in raw["scorings"] if s != {"sensor_agg": "mean", "normalizer": "none"}]
    _write(p, raw)
    with pytest.raises(ConfigError, match="tie_break"):
        op.generate(root)


def test_defect_static_level_missing_from_analysis_plan(data, aplan):
    alt = dataclasses.replace(aplan, static_pct=(98.0, 99.5))
    with pytest.raises(AssertionError):
        check_levels_in_analysis(data, alt)


def test_defect_hash_altered(tmp_path, data):
    alt = copy.deepcopy(data)
    alt["inputs"][1]["config_sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        check_inputs_hashes(alt, ROOT)
    alt = copy.deepcopy(data)
    alt["inputs"][0]["plan_sha256"] = "f" * 64
    with pytest.raises(AssertionError):
        check_inputs_hashes(alt, ROOT)


def test_defect_model_missing_from_plan(data, cfgs):
    alt = copy.deepcopy(data)
    alt["descriptive_baselines"] = [b for b in alt["descriptive_baselines"] if b["model"] != "pca_pointwise"]
    alt["rq2"]["baselines"] = [b for b in alt["rq2"]["baselines"] if b["model"] != "pca_pointwise"]
    sp.validate_stats_plan(copy.deepcopy(alt))
    assert declared_pairs(alt) != {(m, cfgmod.config_id(cfgs["official"].models[m]))
                                   for m in cfgs["official"].run_models}


def _alter_plan_sha(raw):
    raw["experiments"][1]["plan_sha256"] = "0" * 64


def _alter_plan_on_one_entry(raw):                            # con il piano statistico: rifiutato da load_registry
    raw["experiments"][1].update(analysis_plan=None, plan_sha256=None)


def _alter_stats_sha(raw):                                    # registro valido: lo scarta solo il controllo
    raw["stats_plan"]["stats_plan_sha256"] = "0" * 64


def _alter_not_complete(raw):                                 # stato da 9e con complete false: registro valido
    raw["complete"] = False


def _alter_complete_without_stats_plan(raw):                  # rifiutato da load_registry, quindi dal controllo
    raw["stats_plan"] = None


def _alter_code(raw):
    raw["code"]["files"]["configs/tuning/grid.yaml"] = "0" * 40


def _alter_config_sha(raw):
    raw["experiments"] = raw["experiments"][:1]
    raw["experiments"][0]["config_sha256"] = "0" * 64


@pytest.mark.parametrize("alter, error", [(_alter_plan_sha, AssertionError),
                                          (_alter_plan_on_one_entry, frozen.FrozenError),
                                          (_alter_stats_sha, AssertionError),
                                          (_alter_not_complete, AssertionError),
                                          (_alter_complete_without_stats_plan, frozen.FrozenError),
                                          (_alter_code, AssertionError),
                                          (_alter_config_sha, AssertionError)])
def test_defect_registry_altered(tmp_path, alter, error):
    root = _copy_configs(tmp_path)
    raw = load_yaml_strict(frozen.registry_path(root))
    alter(raw)
    _write(frozen.registry_path(root), raw)
    with pytest.raises(error):
        check_registry_at_9e(root)


def test_registry_copy_passes_the_check(tmp_path):
    check_registry_at_9e(_copy_configs(tmp_path))             # controllo: la copia inalterata passa


def test_defect_exclusions_differ(data):
    alt = copy.deepcopy(data)
    alt["exclusions"]["nan_rows"]["nonfinite_score"] = "exclude_fit"
    assert alt["exclusions"] != EXCLUSIONS_D44


def test_defect_official_config_edited_is_refused(tmp_path):
    root = _copy_configs(tmp_path)
    p = root / ODIR_REL / "official_tau0.yaml"
    p.write_text(p.read_text(encoding="utf-8").replace("min_range: 0.0", "min_range: 0.01"), encoding="utf-8")
    with pytest.raises(ConfigError, match="make_official_experiments"):
        op.generate(root)


# ------------------------------------------------------------------ generatore: regole dagli attributi delle classi
def test_block_rules_come_from_class_attributes(monkeypatch):
    """Se il modello di previsione ammettesse tutti i ts_agg e i window_time_agg, i blocchi B di RQ1a e B2 di RQ1b
    coinciderebbero con A e B1: il generatore si ferma invece di produrre blocchi duplicati (D-42 (f))."""
    from src.utils import schema
    cls = schema.model_class("lstm_forecaster")
    monkeypatch.setattr(cls, "allowed_ts_aggs", None)
    with pytest.raises(ConfigError, match="D-42"):
        op.build_plans(op.load_sources())


def test_constants_match_code_constants():
    assert op.CANONICAL_STATIC in op.STATIC_LEVELS
    assert op.MIN_MACHINES_PER_GROUP == sp.MIN_MACHINES_PER_GROUP
    assert op.N_BOOT >= sp.OFFICIAL_MIN_N_BOOT
    assert tuple(op.RQ3_DESCRIPTORS) == sp.TABLE_DESCRIPTORS
    assert set(op.EXPERIMENTS) == set(EXPERIMENTS) and op.EXPERIMENTS == {n: f for f, (n, _) in
                                                                         off.EXPERIMENTS.items()}
    assert sel.check_tie_break_covers_plan(tg.load_grid(), ap.load_analysis_plan(ROOT / AN_REL)) == []


# ------------------------------------------------------------------ script
def _script(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "make_official_plans.py"), *map(str, args)],
                          capture_output=True, encoding="utf-8", env=env)


def test_script_check_and_write(tmp_path):
    assert _script("--check").returncode == 0
    root = _copy_configs(tmp_path)
    (root / AN_REL).unlink()
    r = _script("--check", "--root", root)
    assert r.returncode == 1 and "diverso o mancante" in r.stdout
    assert not (root / AN_REL).exists()                                # --check non scrive
    shutil.rmtree(root / "configs" / "stats")
    assert _script("--root", root).returncode == 0
    assert _script("--check", "--root", root).returncode == 0
    for rel in (AN_REL, ST_REL):
        assert (root / rel).read_text(encoding="utf-8") == (ROOT / rel).read_text(encoding="utf-8")
    p = root / "configs" / "tuning" / "grid.yaml"
    p.write_text(p.read_text(encoding="utf-8").replace("k: ", "k_bad: ", 1), encoding="utf-8")
    assert _script("--check", "--root", root).returncode == 2


def test_other_generators_unaffected():
    for s in ("make_official_experiments.py", "make_tuning_experiments.py", "make_split_experiments.py"):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / s), "--check"], capture_output=True,
                           encoding="utf-8", env=env)
        assert r.returncode == 0, (s, r.stdout, r.stderr)
