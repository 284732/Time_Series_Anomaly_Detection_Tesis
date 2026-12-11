"""
F10 passo 8d: prova completa ``fit`` → ``analyze`` → ``stats`` → ``report`` su dati sintetici, ``kind: official``, in
``tmp_path`` (fixture ``tests/fixtures/official_trial.py``), con i piani prodotti dallo stesso generatore di 8c
(``official_plans.build_plans``, ``n_past`` scalati).

Compromessi dichiarati (``ot.COMPROMISES``): 2 seed invece di 5, ``max_epochs`` 2, 15 macchine sintetiche (5 per
gruppo) con serie brevi e 12 sensori, ``n_past`` divisi per 20. Struttura di blocchi e livelli identica a quella dei
piani ufficiali (test 1). Controlli:
  * nessun livello dichiarato nei piani assente nelle uscite: tabelle ``free``/``thr`` per modello, unità di
    ``stats`` (blocchi di RQ1a e RQ1b a prodotto completo, RQ2, RQ4, descrittive, concordanza), report;
  * RQ2 e RQ3 calcolate (15 macchine, 5 per gruppo); concordanza tra metriche con r_K non banali (6 modelli);
  * durata della prova per stadio (stampata, ``-s``).
"""

import json
import math
import os
import shutil
import stat
import tempfile
import time
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from src.pipeline import analyze as an
from src.pipeline import fit as fitmod
from src.pipeline.store import MAX_STATS_PATH_CHARS, Store
from src.reporting import report as rp
from src.stats import plan as sp
from src.stats import run as rn
from src.tuning import official_plans as op
from src.utils import config as cfgmod
from src.utils import frozen
from tests.fixtures import official as of
from tests.fixtures import official_trial as ot

pytestmark = pytest.mark.slow
EXPS = ("official", "official_tau0")


@pytest.fixture(scope="module")
def trial():
    # Cartella corta (non tmp_path): i percorsi di stats hanno una soglia di 250 caratteri (StatsPathTooLong) e la
    # base di tmp_path ne usa ~78 contro i 32 della radice del repository.
    base = Path(tempfile.mkdtemp(prefix="t8d_"))
    env = ot.build_trial_repo(base / "repo")
    t, kw = {}, {"datasets_dir": env["datasets_dir"], "repo_root": env["root"]}

    def timed(label, fn):
        t0 = time.perf_counter()
        out = fn()
        t[label] = time.perf_counter() - t0
        print(f"\n[8d] {label}: {t[label]:.1f} s", flush=True)
        return out
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(env["root"])
            start = time.perf_counter()
            for n, k in zip(EXPS, ("exp", "exp_tau0")):
                timed(f"fit {n}", lambda k=k: fitmod.run_fit(env[k], **kw))
            env["aids"] = {n: timed(f"analyze {n}", lambda k=k: an.run_analysis(env[k], env["plan"], **kw)).analysis_id
                           for n, k in zip(EXPS, ("exp", "exp_tau0"))}
            ins = [(env["exp"], env["aids"]["official"]), (env["exp_tau0"], env["aids"]["official_tau0"])]
            env["report"] = timed("stats", lambda: rn.run_stats(env["stats"], ins, **kw))
            env["report_dir"] = timed("report", lambda: rp.write_report(env["report"].stats_dir, base / "report"))
            t["totale"] = time.perf_counter() - start
        env["durations"] = t
        env["store"] = Store(env["root"] / frozen.load_experiment(env["root"], env["exp"]).store_root)
        yield env
    finally:
        shutil.rmtree(base, onexc=_force_remove)                        # oggetti git in sola lettura su Windows


def _force_remove(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip", keep_default_na=True, low_memory=False)


def _stats_table(trial, name):
    return _table(trial["report"].stats_dir / "tables" / f"{name}.csv.gz")


def _norm_thr(policy, level, n_past):
    lv = None if level is None or (isinstance(level, float) and math.isnan(level)) else float(level)
    n = None if n_past is None or (isinstance(n_past, float) and math.isnan(n_past)) else int(n_past)
    return (policy, lv, n)


def _thr_of(d):
    return _norm_thr(d["policy"], d.get("level"), d.get("n_past"))


# ---------------------------------------------------------------- 1. compromessi dichiarati, struttura identica
def _scale_n_past(obj):
    m = dict(zip(op.N_PAST, ot.N_PAST))
    if isinstance(obj, dict):
        return {k: (m[v] if k == "n_past" else _scale_n_past(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scale_n_past(v) for v in obj]
    return obj


def test_trial_plans_equal_official_plans_up_to_scaled_n_past(trial):
    real, syn = trial["real_plans"], trial["plans"]
    assert syn["analysis"] == _scale_n_past(real["analysis"])
    assert {k: v for k, v in syn["stats"].items() if k != "inputs"} == \
        {k: v for k, v in _scale_n_past(real["stats"]).items() if k != "inputs"}
    assert [i["experiment"] for i in syn["stats"]["inputs"]] == list(EXPS)


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("models",):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


@pytest.mark.parametrize("name", EXPS)
def test_trial_configs_differ_from_official_only_by_declared_compromises(trial, name):
    real = _flat(cfgmod.load_yaml_strict(ot.ROOT / of.EXP[name]))
    syn = _flat(cfgmod.load_yaml_strict(trial["root"] / of.EXP[name]))
    assert real.keys() == syn.keys()
    diff = {k for k in real if real[k] != syn[k]}
    assert diff == {k for k in ot.COMPROMISES if k in real}
    assert syn["models"] == real["models"] and syn["run_models"] == real["run_models"]


# ---------------------------------------------------------------- 2. run completo e durata
def test_trial_runs_every_stage_with_official_provenance(trial):
    rows = trial["store"].read_registry()
    assert {r["kind"] for r in rows} == {"official"} and {r["dirty"] for r in rows} == {"false"}
    assert {r["stage"] for r in rows if r["status"] == "completed"} == {"fit", "analyze", "stats"}
    assert any(trial["report_dir"].iterdir())
    print("\nDurata della prova 8d (s): " + ", ".join(f"{k} {v:.1f}" for k, v in trial["durations"].items()))


def test_longest_stats_path_from_the_real_repository_root_is_under_the_threshold(trial):
    """I file temporanei di stats (``stats_tmp/.../.<nome>.<32 hex>.part``) dalla radice vera del repository, con
    ``store_root`` e ``stats.name`` ufficiali, restano sotto ``MAX_STATS_PATH_CHARS`` (con i nomi dei blocchi di 8c)."""
    sdir = trial["report"].stats_dir
    run_id = "0" * len(trial["report"].run_id)
    store_root = frozen.load_experiment(ot.ROOT, ot.ROOT / of.EXP["official"]).store_root
    base = ot.ROOT / store_root / "runs" / "official" / op.STATS_NAME / run_id / "stats_tmp"
    lengths = {f.relative_to(sdir).as_posix(): len(os.path.abspath(base / f.relative_to(sdir).parent /
                                                                   f".{f.name}.{'0' * 32}.part"))
               for f in sdir.rglob("*") if f.is_file()}
    worst = max(lengths, key=lengths.get)
    print(f"\n[8d] percorso di stats più lungo dalla radice vera: {lengths[worst]} caratteri ({worst}), soglia "
          f"{MAX_STATS_PATH_CHARS}")
    assert lengths[worst] <= MAX_STATS_PATH_CHARS


# ---------------------------------------------------------------- 3. tabelle di analisi: ogni livello presente
def _analysis(trial, exp, table):
    return _table(trial["store"].analysis_dir("official", exp, trial["aids"][exp]) / "tables" / f"{table}.csv.gz")


def _expected_levels(plan, model):
    native = sp.is_native(model)
    scorings = {("none", "native", "none")} if native else {
        (w, s["sensor_agg"], s["normalizer"]) for w in plan["window_time_aggs"]
        if w in sp.model_window_time_aggs(model) for s in plan["scorings"]}
    ts_aggs = {t for t in plan["ts_aggs"] if t in sp.model_ts_aggs(model)}
    th = plan["thresholds"]
    thresholds = ({(sp.STATIC, float(lv), None) for lv in th["static_pct"]}
                  | {(pol, float(r["level"]), int(r["n_past"])) for pol in sp.ROLLING for r in th[pol]}
                  | ({(sp.ORACLE, None, None)} if th["oracle"] else set()))
    return scorings, ts_aggs, thresholds


def check_analysis_levels(plan, run_models, free, thr):
    assert set(free["machine"]) == set(thr["machine"]) == set(ot.EVAL)
    assert set(run_models) <= set(free["model"]) and set(run_models) <= set(thr["model"])
    for m in run_models:
        scorings, ts_aggs, thresholds = _expected_levels(plan, m)
        for df in (free, thr):
            d = df[df["model"] == m]
            assert set(d["scenario"]) == set(plan["scenarios"]), m
            assert set(zip(d["window_time_agg"], d["sensor_agg"], d["normalizer"])) == scorings, m
            assert set(d["ts_agg"]) == ts_aggs, m
            det = set(d["deterministic"].astype(bool))
            assert len(det) == 1, m
            assert set(d["seed"]) == ({ot.SEEDS[0]} if det == {True} else set(ot.SEEDS)), m
        d = thr[thr["model"] == m]
        got = {_norm_thr(p, lv, n) for p, lv, n in zip(d["threshold_policy"], d["threshold_level"], d["n_past"])}
        assert got == thresholds, m
        pa = d[d["pa"].astype(bool)]
        assert set(pa["threshold_policy"]) == set(plan["pa"]), m
        rolling = d[d["threshold_policy"].isin(sp.ROLLING)]
        assert set(rolling["ts_agg"]) == {"last"}, m                           # D-24


@pytest.fixture(scope="module")
def analysis_tables(trial):
    return {e: (_analysis(trial, e, "free"), _analysis(trial, e, "thr")) for e in EXPS}


@pytest.mark.parametrize("exp", EXPS)
def test_analysis_tables_contain_every_declared_level_for_every_model(trial, analysis_tables, exp):
    cfg = frozen.load_experiment(trial["root"], trial["root"] / of.EXP[exp])
    check_analysis_levels(trial["plans"]["analysis"], cfg.run_models, *analysis_tables[exp])


@pytest.mark.parametrize("drop", ["static_99.5", "n_past_72", "scenario_test_context"])
def test_defect_missing_analysis_level_is_detected(trial, analysis_tables, drop):
    """Prova di difetto: un livello dichiarato tolto alle uscite di un solo modello → il controllo fallisce."""
    cfg = frozen.load_experiment(trial["root"], trial["root"] / of.EXP["official"])
    free, thr = analysis_tables["official"]
    m = "lstm_forecaster"
    if drop == "static_99.5":
        bad = (thr["model"] == m) & (thr["threshold_policy"] == sp.STATIC) & (thr["threshold_level"] == 99.5)
    elif drop == "n_past_72":
        bad = (thr["model"] == m) & (thr["n_past"] == ot.N_PAST[1])
    else:
        bad = (thr["model"] == m) & (thr["scenario"] == "test_context")
    assert bad.any()
    with pytest.raises(AssertionError):
        check_analysis_levels(trial["plans"]["analysis"], cfg.run_models, free, thr[~bad])


# ---------------------------------------------------------------- 4. unità di stats: ogni livello presente
FACTOR_COLUMNS = {"ts_agg": ("ts_agg",), "scenario": ("scenario",), "pa": ("pa",),
                  "threshold": ("threshold_policy", "threshold_level", "n_past"),
                  "scoring": ("window_time_agg", "sensor_agg", "normalizer"), "preproc": ("experiment",)}


def _level(factor, v):
    if factor == "threshold":
        return _thr_of(v)
    if factor == "scoring":
        return tuple(v[k] for k in sp.SCORING_KEYS)
    return v


def _row_level(factor, row):
    if factor == "threshold":
        return _norm_thr(row["threshold_policy"], row["threshold_level"], row["n_past"])
    if factor == "scoring":
        return tuple(row[k] for k in sp.SCORING_KEYS)
    if factor == "pa":
        return bool(row["pa"])
    return row[FACTOR_COLUMNS[factor][0]]


@pytest.fixture(scope="module")
def mt(trial):
    return _stats_table(trial, "machine_table")


def check_rq1_blocks(blocks, mt, sec):
    assert {b["name"] for b in blocks} == set(mt.loc[mt["rq"] == sec, "block"])
    for b in blocks:
        rows = mt[(mt["rq"] == sec) & (mt["block"] == b["name"])]
        assert set(rows["metric"]) == {b["metric"]}, b["name"]
        # baseline random accanto ai modelli del blocco (ruolo proprio); nel primary deduplicata tra ts_agg (D-72 V12)
        rnd = rows[rows["model"] == sp.RANDOM]
        assert set(rnd["model_role"]) <= {"random_baseline"}, b["name"]
        rows = rows[rows["model"] != sp.RANDOM]
        factors = list(b["factors"])
        expected = {(m["model"],) + combo for m in b["models"]
                    for combo in product(*[[_level(f, v) for v in b["factors"][f]] for f in factors])}
        for machine, g in rows.groupby("machine"):
            got = [(r["model"],) + tuple(_row_level(f, r) for f in factors) for _, r in g.iterrows()]
            assert len(got) == len(set(got)) and set(got) == expected, (b["name"], machine)
        assert set(rows["machine"]) == set(ot.EVAL), b["name"]


@pytest.mark.parametrize("sec", ["rq1a", "rq1b"])
def test_rq1_blocks_are_complete_products_of_declared_levels(trial, mt, sec):
    check_rq1_blocks(trial["plans"]["stats"][sec]["blocks"], mt, sec)


@pytest.mark.parametrize("sec, block, column, value", [("rq1a", "a_f1", "ts_agg", "mean"),
                                                      ("rq1b", "b1_f1", "experiment", "official_tau0"),
                                                      ("rq1b", "b2_ap_norm", "sensor_agg", "top5")])
def test_defect_missing_rq1_level_is_detected(trial, mt, sec, block, column, value):
    """Prova di difetto: un livello tolto a un blocco per una sola macchina → il controllo fallisce."""
    bad = (mt["rq"] == sec) & (mt["block"] == block) & (mt["machine"] == ot.EVAL[0]) & (mt[column] == value) \
        & (mt["model"] != sp.RANDOM)
    assert bad.any()
    with pytest.raises(AssertionError):
        check_rq1_blocks(trial["plans"]["stats"][sec]["blocks"], mt[~bad], sec)


def test_rq4_descriptive_and_rq2_units_cover_declared_levels(trial, mt):
    plan = trial["plans"]["stats"]
    r4 = mt[mt["rq"] == "rq4"]
    assert set(r4["model"]) == {m["model"] for m in plan["rq4"]["models"]}
    got = {_norm_thr(p, lv, n) for p, lv, n in zip(r4["threshold_policy"], r4["threshold_level"], r4["n_past"])}
    assert got == {_thr_of(t) for t in plan["rq4"]["thresholds"]}
    assert set(plan["rq4"]["metrics"]) | set(plan["rq4"]["descriptive_metrics"]) <= set(r4["metric"])
    r2 = mt[mt["rq"] == "rq2"]
    declared = [plan["rq2"]["reference"], *plan["rq2"]["family"], *plan["rq2"]["baselines"]]
    assert {m["model"] for m in declared} <= set(r2["model"])
    assert set(r2["machine"]) == set(ot.EVAL)
    desc = _stats_table(trial, "descriptives")
    canon = _stats_json(trial)["plan"]["descriptive"]                     # descriptive/<i> = voce i in ordine canonico
    key = lambda x: json.dumps(x, sort_keys=True)                          # noqa: E731
    assert sorted(map(key, canon)) == sorted(map(key, plan["descriptive"]))
    assert set(desc["unit"]) == {f"descriptive/{i}" for i in range(len(canon))}
    for i, e in enumerate(canon):
        d = desc[desc["unit"] == f"descriptive/{i}"]
        assert set(d["metric"]) == {e["metric"]}, i
        assert {m["model"] for m in plan["rq1a"]["metric_concordance"]["models"]} <= set(d["model"]), i
        u = mt[mt["unit"] == f"descriptive/{i}"]
        assert set(u["scenario"]) == {e["scenario"]} and set(u["ts_agg"]) == {e["ts_agg"]}, i


# ---------------------------------------------------------------- 5. RQ2 e RQ3 calcolate
def _stats_json(trial):
    return json.loads((trial["report"].stats_dir / "stats.json").read_text(encoding="utf-8"))


def test_rq2_and_rq3_are_computed_with_five_machines_per_group(trial):
    doc = _stats_json(trial)
    assert doc["rq"]["rq2"]["status"] == "computable" and doc["rq"]["rq3"]["status"] == "computable"
    plan = trial["plans"]["stats"]
    summ = _stats_table(trial, "rq2_summary")
    assert {m["model"] for m in plan["rq2"]["family"]} <= set(summ["model"])
    sens = _stats_table(trial, "rq2_delta_sensitivity")
    assert set(plan["rq2"]["delta_sensitivity"]) <= set(sens["delta"])
    rq3 = _stats_table(trial, "rq3_correlations")
    assert set(plan["rq3"]["descriptors"]) <= set(rq3["descriptor"])


# ---------------------------------------------------------------- 6. concordanza tra metriche
def test_metric_concordance_has_nontrivial_kendall(trial):
    plan = trial["plans"]["stats"]["rq1a"]["metric_concordance"]
    tau = _stats_table(trial, "concordance_tau")
    metrics = set(plan["metrics"])
    assert metrics <= set(tau["metric_a"]) | set(tau["metric_b"])
    rk = tau["tau_b"].astype(float)                                        # r_K per macchina (D-78)
    assert rk.notna().any()
    finite = rk[rk.notna()]
    assert (finite.abs() < 1).any() and finite.nunique() > 1               # non banali: non tutti ±1 né costanti


# ---------------------------------------------------------------- 7. report
def test_report_mentions_every_block(trial):
    text = "\n".join(p.read_text(encoding="utf-8") for p in trial["report_dir"].rglob("*")
                     if p.is_file() and p.suffix in (".md", ".html", ".txt", ".csv"))
    plan = trial["plans"]["stats"]
    for sec in ("rq1a", "rq1b"):
        for b in plan[sec]["blocks"]:
            assert b["name"] in text, (sec, b["name"])
