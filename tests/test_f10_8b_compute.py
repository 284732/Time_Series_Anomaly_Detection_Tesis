"""
F10 passo 8b: calcoli nuovi dello stadio di statistica, come funzioni pure (D-30, D-78).

  * Sensibilità di δ (``rq2.delta_sensitivity_rows``): regola a quattro esiti con ogni δ agli stessi IC di RQ2; righe
    ``sensitivity`` sempre ``exploratory``; la riga ``primary`` ripete l'esito principale con la sua inferenza.
  * Concordanza tra metriche (``concordance.assemble_concordance``): r_K = τ-b per macchina tra i ranking di due
    metriche; insieme di macchine per coppia = macchine con tutti i modelli definiti per entrambe le metriche; r_K delle
    medie sullo stesso insieme; inversioni = segni di Δ rispetto al riferimento strettamente opposti, Δ = 0 pareggio.
  * Unità dei filtri, ruoli e controlli degli ingressi per la concordanza.
"""

import copy
import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from src.stats import aggregate as agg
from src.stats import concordance as cc
from src.stats import decisions as dc
from src.stats import filters as flt
from src.stats import inputs as si
from src.stats import plan as sp
from src.stats import rq2
from tests.test_f10_8b_plan import _full
from tests.test_f7_plan import _conv, _lstm, _pca, _plan, _rz

IDENT = ("model", "config_id", "window_time_agg", "sensor_agg", "normalizer")


# ---------------------------------------------------------------- sensibilità di δ
def _summary(rows):
    """Righe di rq2_summary minime: ``rows`` = [(scored, role, lower, upper, outcome, inference)]."""
    out = []
    for m, role, lo, up, outcome, inf in rows:
        r = {k: m[k] for k in IDENT}
        r.update(rq="rq2", model_role=role, inference=inf, statistic="delta_mean" if role != "reference" else
                 "metric_mean", metric="ap_norm", theta_hat=0.0 if lo != lo else (lo + up) / 2, lower=lo, upper=up,
                 ci_level=1 - 0.05 / 2, outcome=outcome, delta=0.05, m=2, alpha=0.05,
                 status="computable" if role == "compared" else None, reason=None)
        out.append(r)
    return pd.DataFrame(out)


def test_delta_sensitivity_applies_the_rule_to_the_same_intervals():
    plan = sp.validate_stats_plan(_full())                   # δ = 0,05; sensibilità [0,02; 0,10]
    conv, lstm = _conv(), _lstm()
    summ = _summary([(_pca(), "reference", np.nan, np.nan, None, "exploratory"),
                     (conv, "compared", 0.03, 0.08, "inconclusive", "exploratory"),
                     (lstm, "compared", -0.04, 0.045, "equivalent", "exploratory")])
    out = rq2.delta_sensitivity_rows(plan, summ)
    assert list(out.columns) == list(rq2.SENSITIVITY_COLUMNS)
    assert set(out["model"]) == {"conv_autoencoder", "lstm_autoencoder"}        # mai riferimento o baseline
    got = {(r["model"], r["delta"]): r for _, r in out.iterrows()}
    for (m, lo, up) in (("conv_autoencoder", 0.03, 0.08), ("lstm_autoencoder", -0.04, 0.045)):
        for d in (0.02, 0.05, 0.10):
            r = got[(m, d)]
            assert r["outcome"] == dc.decide(lo, up, d)
            assert r["lower"] == lo and r["upper"] == up and r["ci_level"] == plan.ci_level
            assert r["delta_role"] == ("primary" if d == 0.05 else "sensitivity")
    assert got[("conv_autoencoder", 0.02)]["outcome"] == "superior"
    assert got[("conv_autoencoder", 0.10)]["outcome"] == "equivalent"
    assert got[("lstm_autoencoder", 0.02)]["outcome"] == "inconclusive"
    # la riga primary coincide con l'esito principale
    for m, outcome in (("conv_autoencoder", "inconclusive"), ("lstm_autoencoder", "equivalent")):
        assert got[(m, 0.05)]["outcome"] == outcome
    # ordine: membri come nella famiglia, δ crescente
    assert list(out["delta"]) == [0.02, 0.05, 0.10] * 2


def test_delta_sensitivity_rows_are_always_exploratory_and_primary_keeps_its_inference():
    p = _full()
    p["stats"]["kind"] = "official"
    p["rq2"]["ci"]["n_boot"] = 10_000
    plan = sp.validate_stats_plan(p)
    summ = _summary([(_pca(), "reference", np.nan, np.nan, None, "confirmatory"),
                     (_conv(), "compared", 0.03, 0.08, "inconclusive", "confirmatory"),
                     (_lstm(), "compared", 0.06, 0.09, "superior", "confirmatory")])
    out = rq2.delta_sensitivity_rows(plan, summ)
    assert set(out.loc[out["delta_role"] == "sensitivity", "inference"]) == {"exploratory"}
    assert set(out.loc[out["delta_role"] == "primary", "inference"]) == {"confirmatory"}


def test_delta_sensitivity_without_intervals_has_no_outcome():
    plan = sp.validate_stats_plan(_full())
    summ = _summary([(_pca(), "reference", np.nan, np.nan, None, "exploratory"),
                     (_conv(), "compared", np.nan, np.nan, None, "exploratory"),
                     (_lstm(), "compared", np.nan, np.nan, None, "exploratory")])
    summ["status"] = "not_computable"
    summ["reason"] = "gruppo sotto il minimo"
    out = rq2.delta_sensitivity_rows(plan, summ)
    assert out["outcome"].isna().all() and set(out["status"]) == {"not_computable"}
    assert set(out["reason"]) == {"gruppo sotto il minimo"}


def test_delta_sensitivity_null_gives_no_rows():
    with pytest.raises(ValueError):
        rq2.delta_sensitivity_rows(sp.validate_stats_plan(_plan()), _summary([]))


# ---------------------------------------------------------------- concordanza: tabella per macchina sintetica
MODELS = {"pca": _pca(), "conv_autoencoder": _conv(), "lstm_autoencoder": _lstm()}


def _plan_conc(metrics=("ap_norm", "roc_auc", "f1"), models=("pca", "conv_autoencoder", "lstm_autoencoder")):
    p = _full()
    c = p["rq1a"]["metric_concordance"]
    c["metrics"] = list(metrics)
    c["models"] = [MODELS[m] for m in models]
    c["reference"] = _pca()
    if not any(sp.metric_table(m) == "thr" for m in metrics):
        c["threshold"] = None
    return sp.validate_stats_plan(p)


def _mt(values, groups=None):
    """values: {metric: {machine: {model: valore}}} → righe della tabella per macchina delle unità di concordanza."""
    rows = []
    for metric, by_m in values.items():
        for machine, d in by_m.items():
            for model, v in d.items():
                r = {k: MODELS[model][k] for k in IDENT}
                r.update(unit=f"{cc.UNIT_PREFIX}{metric}", rq=cc.RQ, block=metric, metric=metric, machine=machine,
                         group=(groups or {}).get(machine, "1"), value_mean=v, experiment="synth_conv_pca",
                         model_role="reference" if model == "pca" else "compared", inference="exploratory")
                rows.append(r)
    return pd.DataFrame(rows)


def _vals(rng, machines, models=("pca", "conv_autoencoder", "lstm_autoencoder")):
    return {m: {k: float(rng.random()) for k in models} for m in machines}


def test_pairs_are_all_unordered_pairs_in_canonical_order():
    plan = _plan_conc(("ap_norm", "roc_auc", "vus_pr", "f1"))
    rng = np.random.default_rng(0)
    vals = {m: _vals(rng, ["a", "b"]) for m in ("ap_norm", "roc_auc", "vus_pr", "f1")}
    r = cc.assemble_concordance(plan, _mt(vals), ("a", "b"))
    pairs = [(p["metric_a"], p["metric_b"]) for p in r.stats_json["pairs"]]
    assert pairs == list(itertools.combinations(["ap_norm", "f1", "roc_auc", "vus_pr"], 2)) and len(pairs) == 6


def test_tau_per_machine_matches_scipy_variant_b_and_is_exploratory():
    plan = _plan_conc(("ap_norm", "roc_auc"))
    a = {"m1": {"pca": 0.1, "conv_autoencoder": 0.5, "lstm_autoencoder": 0.5},
         "m2": {"pca": 0.3, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.9}}
    b = {"m1": {"pca": 0.6, "conv_autoencoder": 0.7, "lstm_autoencoder": 0.65},
         "m2": {"pca": 0.9, "conv_autoencoder": 0.1, "lstm_autoencoder": 0.5}}
    r = cc.assemble_concordance(plan, _mt({"ap_norm": a, "roc_auc": b}), ("m1", "m2"))
    tau = r.tables["concordance_tau"]
    order = ["conv_autoencoder", "lstm_autoencoder", "pca"]
    for m in ("m1", "m2"):
        want = kendalltau([a[m][k] for k in order], [b[m][k] for k in order], variant="b").statistic
        got = tau[tau["machine"] == m].iloc[0]
        assert got["tau_b"] == pytest.approx(want, rel=1e-14) and got["status"] == "defined"
        assert (got["metric_a"], got["metric_b"]) == ("ap_norm", "roc_auc")
    for name, df in r.tables.items():
        assert set(df["inference"]) == {"exploratory"}, name
    assert r.stats_json["inference"] == "exploratory"


def test_all_tied_ranking_is_undefined_and_never_dropped():
    plan = _plan_conc(("ap_norm", "roc_auc"))
    a = {"m1": {"pca": 0.5, "conv_autoencoder": 0.5, "lstm_autoencoder": 0.5},
         "m2": {"pca": 0.1, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.3}}
    b = {"m1": {"pca": 0.1, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.3},
         "m2": {"pca": 0.1, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.3}}
    r = cc.assemble_concordance(plan, _mt({"ap_norm": a, "roc_auc": b}), ("m1", "m2"))
    tau = r.tables["concordance_tau"].set_index("machine")
    assert tau.loc["m1", "status"] == "undefined_all_tied" and np.isnan(tau.loc["m1", "tau_b"])
    assert tau.loc["m2", "tau_b"] == 1.0
    s = r.tables["concordance_tau_summary"].iloc[0]
    assert (s["n_defined"], s["n_undefined"], s["n_machines"]) == (1, 1, 2)


def test_machine_set_per_pair_and_means_on_the_pair_set():
    """m3 non ha lstm in f1: esce dalle coppie con f1 e resta nella coppia (ap_norm, roc_auc). Le medie della coppia
    (ap_norm, f1) si calcolano senza m3, anche per ap_norm."""
    plan = _plan_conc(("ap_norm", "roc_auc", "f1"))
    ap = {"m1": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.4},
          "m2": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.4},
          "m3": {"pca": 0.9, "conv_autoencoder": 0.0, "lstm_autoencoder": 0.0}}      # da solo ribalterebbe le medie
    roc = copy.deepcopy(ap)
    f1 = {"m1": {"pca": 0.1, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.3},
          "m2": {"pca": 0.1, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.3},
          "m3": {"pca": 0.5, "conv_autoencoder": 0.1}}
    r = cc.assemble_concordance(plan, _mt({"ap_norm": ap, "roc_auc": roc, "f1": f1}), ("m1", "m2", "m3"))
    pairs = {(p["metric_a"], p["metric_b"]): p for p in r.stats_json["pairs"]}
    assert pairs[("ap_norm", "roc_auc")]["machines"] == ["m1", "m2", "m3"]
    assert pairs[("ap_norm", "f1")]["machines"] == ["m1", "m2"]
    assert pairs[("f1", "roc_auc")]["machines"] == ["m1", "m2"]
    ex = pairs[("ap_norm", "f1")]["excluded"]
    assert ex == [{"machine": "m3", "missing": ["f1:lstm_autoencoder"]}]
    means = r.tables["concordance_tau_means"].set_index(["metric_a", "metric_b"])
    # sulle macchine della coppia ap_norm e f1 hanno lo stesso ordine: r_K = 1; con m3 le medie di ap_norm darebbero
    # pca primo e r_K < 1
    assert means.loc[("ap_norm", "f1"), "tau_b"] == 1.0 and means.loc[("ap_norm", "f1"), "n_machines"] == 2
    assert means.loc[("ap_norm", "roc_auc"), "n_machines"] == 3
    summ = r.tables["concordance_tau_summary"].set_index(["metric_a", "metric_b"])
    assert summ.loc[("ap_norm", "f1"), "n_machines_excluded"] == 1


def test_nonfinite_value_counts_as_missing_and_absent_machine_is_listed():
    plan = _plan_conc(("ap_norm", "roc_auc"))
    a = {"m1": {"pca": 0.2, "conv_autoencoder": np.nan, "lstm_autoencoder": 0.4},
         "m2": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.4}}
    b = copy.deepcopy(a)
    b["m1"]["conv_autoencoder"] = 0.3
    r = cc.assemble_concordance(plan, _mt({"ap_norm": a, "roc_auc": b}), ("m1", "m2", "m9"))
    p = r.stats_json["pairs"][0]
    assert p["machines"] == ["m2"]
    assert p["excluded"] == [{"machine": "m1", "missing": ["ap_norm:conv_autoencoder"]},
                             {"machine": "m9", "missing": ["absent_after_filters"]}]


def test_sign_inversions_strict_opposition_and_ties():
    plan = _plan_conc(("ap_norm", "roc_auc"))
    # Δ rispetto a pca: m1 conv +/+ (kept), m2 conv +/− (inverted), m3 conv 0/+ (tie), m4 conv −/0 (tie)
    a = {"m1": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.1},
         "m2": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.1},
         "m3": {"pca": 0.2, "conv_autoencoder": 0.2, "lstm_autoencoder": 0.1},
         "m4": {"pca": 0.2, "conv_autoencoder": 0.1, "lstm_autoencoder": 0.1}}
    b = {"m1": {"pca": 0.5, "conv_autoencoder": 0.6, "lstm_autoencoder": 0.4},
         "m2": {"pca": 0.5, "conv_autoencoder": 0.4, "lstm_autoencoder": 0.4},
         "m3": {"pca": 0.5, "conv_autoencoder": 0.6, "lstm_autoencoder": 0.4},
         "m4": {"pca": 0.5, "conv_autoencoder": 0.5, "lstm_autoencoder": 0.4}}
    r = cc.assemble_concordance(plan, _mt({"ap_norm": a, "roc_auc": b}), ("m1", "m2", "m3", "m4"))
    inv = r.tables["concordance_inversions"].set_index("model")
    c = inv.loc["conv_autoencoder"]
    assert (c["n_inverted"], c["n_kept"], c["n_tie"], c["n_machines"]) == (1, 1, 2, 4)
    assert c["share_inverted"] == 0.25 and c["share_tie"] == 0.5 and c["model_role"] == "compared"
    assert inv.loc["lstm_autoencoder", "n_kept"] == 4
    assert "pca" not in inv.index                                    # il riferimento non si confronta con sé stesso
    mi = r.tables["concordance_mean_inversions"].set_index("model")
    # Δ medio conv: ap_norm (0.1+0.1+0−0.1)/4 = 0.025 > 0; roc_auc (0.1−0.1+0.1+0)/4 = 0.025 > 0 → kept
    assert mi.loc["conv_autoencoder", "mean_delta_a"] == pytest.approx(0.025)
    assert mi.loc["conv_autoencoder", "mean_delta_b"] == pytest.approx(0.025)
    assert mi.loc["conv_autoencoder", "sign"] == "kept"
    assert mi.loc["lstm_autoencoder", "sign"] == "kept"


def test_mean_sign_inversion_is_detected():
    plan = _plan_conc(("ap_norm", "roc_auc"))
    a = {"m1": {"pca": 0.2, "conv_autoencoder": 0.5, "lstm_autoencoder": 0.1},
         "m2": {"pca": 0.2, "conv_autoencoder": 0.3, "lstm_autoencoder": 0.1}}
    b = {"m1": {"pca": 0.5, "conv_autoencoder": 0.1, "lstm_autoencoder": 0.4},
         "m2": {"pca": 0.5, "conv_autoencoder": 0.4, "lstm_autoencoder": 0.4}}
    r = cc.assemble_concordance(plan, _mt({"ap_norm": a, "roc_auc": b}), ("m1", "m2"))
    mi = r.tables["concordance_mean_inversions"].set_index("model")
    assert mi.loc["conv_autoencoder", "sign"] == "inverted"


def test_same_model_name_with_two_config_ids_keeps_both_identities():
    pca2 = dict(_pca(), config_id="9" * 12)
    MODELS["pca2"] = pca2
    try:
        p = _full()
        p["rq1a"]["metric_concordance"].update(metrics=["ap_norm", "roc_auc"], threshold=None,
                                               models=[_pca(), pca2, _conv()], reference=_pca())
        p["rq2"], p["rq3"] = None, None
        plan = sp.validate_stats_plan(p)
        rng = np.random.default_rng(3)
        vals = {m: _vals(rng, ["a", "b"], ("pca", "pca2", "conv_autoencoder")) for m in ("ap_norm", "roc_auc")}
        r = cc.assemble_concordance(plan, _mt(vals), ("a", "b"))
        inv = r.tables["concordance_inversions"]
        assert sorted(zip(inv["model"], inv["config_id"])) == [("conv_autoencoder", _conv()["config_id"]),
                                                              ("pca", "9" * 12)]
    finally:
        del MODELS["pca2"]


def test_null_concordance_is_refused_by_the_assembler():
    with pytest.raises(ValueError):
        cc.assemble_concordance(sp.validate_stats_plan(_plan()), pd.DataFrame(), ())


# ---------------------------------------------------------------- unità, ruoli, ingressi
def _rows_for_units():
    """Righe preparate minime: una per combinazione rilevante (free e thr)."""
    base = {"experiment": "synth_conv_pca", "diagnostic": False, "scenario": "primary", "ts_agg": "last",
            "pa": False, "threshold_policy": None, "threshold_level": np.nan, "n_past": np.nan}
    rows = []
    for m in (_pca(), _conv(), _lstm(), _rz()):
        for metric in ("ap_norm", "roc_auc", "vus_pr", "ap"):
            rows.append(dict(base, **m, metric=metric, _t="free"))
            rows.append(dict(base, **m, metric=metric, _t="free", ts_agg="mean"))
            rows.append(dict(base, **m, metric=metric, _t="free", scenario="test_context"))
        for lvl in (98.0, 99.0):
            rows.append(dict(base, **m, metric="f1", _t="thr", threshold_policy="static_pct", threshold_level=lvl))
        rows.append(dict(base, **m, metric="f1", _t="thr", threshold_policy="static_pct", threshold_level=98.0,
                         pa=True, diagnostic=True))
    frames = []
    for t in ("free", "thr"):
        df = pd.DataFrame([r for r in rows if r["_t"] == t]).drop(columns="_t")
        frames.append(flt._prepare(df, t, "synth_conv_pca"))
    return pd.concat(frames, ignore_index=True)


def test_concordance_units_exist_only_when_requested_and_select_c0():
    assert not any(u.uid.startswith(cc.UNIT_PREFIX) for u in flt.plan_units(sp.validate_stats_plan(_plan())))
    plan = sp.validate_stats_plan(_full())
    units = {u.uid: u for u in flt.plan_units(plan)}
    conc = sorted(u for u in units if u.startswith(cc.UNIT_PREFIX))
    assert conc == [f"{cc.UNIT_PREFIX}{m}" for m in ("ap_norm", "f1", "roc_auc", "vus_pr")]
    rows = _rows_for_units()
    for metric in ("ap_norm", "f1", "roc_auc", "vus_pr"):
        u = units[f"{cc.UNIT_PREFIX}{metric}"]
        sel = rows[u.mask(rows).to_numpy()]
        assert len(sel) == 4 and set(sel["metric"]) == {metric}          # un modello per riga, solo c0
        assert set(sel["scenario"]) == {"primary"} and set(sel["ts_agg"]) == {"last"}
        assert not sel["diagnostic"].any() and not sel["pa"].astype(bool).any()
        if metric == "f1":
            assert set(sel["threshold_level"]) == {98.0}
        assert u.models == {(m["model"], m["config_id"]) for m in (_pca(), _conv(), _lstm(), _rz())}
        assert not u.diagnostic and u.experiments == ("synth_conv_pca",)


def test_roles_for_concordance_units():
    d = sp.validate_stats_plan(_full()).to_dict()
    role = agg._roles_for(f"{cc.UNIT_PREFIX}ap_norm", d)
    assert role(_pca()) == "reference" and role(_conv()) == "compared"
    assert role(dict(_pca(), sensor_agg="max")) == "compared"        # identità completa, terna compresa


def _inp(free, thr, static=(98.0,), scenarios=("primary",), ts_aggs=("last",)):
    plan = {"scenarios": list(scenarios), "ts_aggs": list(ts_aggs),
            "thresholds": {"static_pct": list(static), "roll_quantile": [], "roll_robust_z": [], "oracle": False}}
    return SimpleNamespace(tables={"free": free, "thr": thr}, analysis_json={"plan": plan})


def _tables(levels=(98.0,), metrics=("ap_norm", "roc_auc", "vus_pr")):
    free, thr = [], []
    for m in (_pca(), _conv(), _lstm(), _rz()):
        for metric in metrics:
            free.append(dict(m, metric=metric, scenario="primary", ts_agg="last"))
        for lvl in levels:
            thr.append(dict(m, metric="f1", scenario="primary", ts_agg="last", pa=False,
                            threshold_policy="static_pct", threshold_level=lvl, n_past=np.nan))
    return pd.DataFrame(free), pd.DataFrame(thr)


def _conc_only_plan():
    p = _full()
    for k in ("rq2", "rq3", "rq4"):
        p[k] = None
    p["rq1b"] = None
    p["inputs"] = p["inputs"][:1]
    return sp.validate_stats_plan(p)


def test_inputs_accept_a_complete_concordance():
    plan = _conc_only_plan()
    fails = []
    si._check_concordance(plan, {"synth_conv_pca": _inp(*_tables())}, fails)
    assert fails == []


@pytest.mark.parametrize("inp, match", [
    (lambda: _inp(*_tables(levels=(99.0,))), "piano di analisi"),            # soglia canonica non calcolata
    (lambda: _inp(*_tables(), static=(99.0,)), "static_pct"),
    (lambda: _inp(*_tables(), scenarios=("test_context",)), "scenario"),
    (lambda: _inp(*_tables(), ts_aggs=("mean",)), "ts_agg"),
    (lambda: _inp(*_tables(metrics=("ap_norm", "roc_auc"))), "vus_pr"),     # metrica senza righe
], ids=["thr_rows", "static", "scenario", "ts_agg", "metric_rows"])
def test_inputs_refuse_missing_metric_or_threshold(inp, match):
    plan = _conc_only_plan()
    fails = []
    si._check_concordance(plan, {"synth_conv_pca": inp()}, fails)
    assert fails and any(__import__("re").search(match, f) for f in fails), fails


def test_inputs_declared_models_include_the_concordance_models():
    p = _full()
    extra = {"model": "lstm_forecaster", "config_id": "5123456789ab", "window_time_agg": "last",
             "sensor_agg": "mean", "normalizer": "std"}
    p["rq1a"]["metric_concordance"]["models"].append(extra)
    d = sp.validate_stats_plan(p).to_dict()
    assert ("lstm_forecaster", "5123456789ab") in si._declared_models(d)


def test_unit_prefix_is_the_same_in_filters_and_concordance():
    assert flt.CONCORDANCE_PREFIX == cc.UNIT_PREFIX and cc.RQ == cc.UNIT_PREFIX.rstrip("/")
