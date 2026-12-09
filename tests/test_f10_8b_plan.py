"""
F10 passo 8b: chiavi nuove del piano statistico (D-30, D-78): ``rq2.delta_sensitivity`` e ``rq1a.metric_concordance``.

Regola di D-73 P5: nessun valore predefinito. Entrambe le chiavi sono obbligatorie e ``null`` vuol dire «non
calcolare». Validazione: δ della sensibilità > 0, unici, diversi da ``rq2.delta``, ordinati nella forma canonica; la
concordanza ha almeno 2 metriche «più alto è meglio» non diagnostiche, la soglia statica se c'è una metrica della
tabella thr, almeno 2 modelli (una terna per modello, quella di rq2 per i suoi modelli), il riferimento tra i modelli,
nessuna baseline. Funzione pura: nessuna lettura di file.
"""

import random

import pytest

from src.pipeline import table_schema as ts
from src.stats import decisions as dc
from src.stats import plan as sp
from tests.test_f7_plan import (_conv, _err, _get, _leaf_paths, _lstm, _mapping_paths, _pca, _plan, _rz,
                                _set, _shuffled, _untr)

STATIC98 = {"policy": "static_pct", "level": 98.0}


def _conc():
    return {"metrics": ["ap_norm", "roc_auc", "vus_pr", "f1"], "threshold": dict(STATIC98),
            "models": [_pca(), _conv(), _lstm(), _rz()], "reference": _pca()}


def _full():
    """Piano d'esempio di F7 con entrambe le chiavi nuove non nulle."""
    p = _plan()
    p["rq2"]["delta_sensitivity"] = [0.02, 0.10]
    p["rq1a"]["metric_concordance"] = _conc()
    return p


# ---------------------------------------------------------------- obbligatorie, null ammesso
@pytest.mark.parametrize("path", [("rq2", "delta_sensitivity"), ("rq1a", "metric_concordance")], ids=str)
def test_new_keys_are_mandatory_and_null_is_admitted(path):
    p = _full()
    _set(p, path, None)
    plan = sp.validate_stats_plan(p)
    assert _get(plan.to_dict(), path) is None
    p = _full()
    del _get(p, path[:-1])[path[-1]]
    _err(p, path[-1])


def test_rq1b_does_not_accept_the_concordance_key():
    p = _full()
    p["rq1b"]["metric_concordance"] = None
    _err(p, "metric_concordance")


def test_full_plan_is_valid_and_hash_differs_from_null_plan():
    full = sp.validate_stats_plan(_full())
    null = sp.validate_stats_plan(_plan())
    assert sp.stats_plan_sha256(full) != sp.stats_plan_sha256(null)
    assert full.to_dict()["rq2"]["delta_sensitivity"] == [0.02, 0.1]
    again = sp.validate_stats_plan(full.to_dict())
    assert again.to_dict() == full.to_dict()


@pytest.mark.parametrize("seed", range(5))
def test_hash_ignores_key_and_list_order_with_new_keys(seed):
    h = sp.stats_plan_sha256(sp.validate_stats_plan(_full()))
    assert sp.stats_plan_sha256(sp.validate_stats_plan(_shuffled(_full(), random.Random(seed)))) == h


# ---------------------------------------------------------------- rq2.delta_sensitivity
def test_delta_sensitivity_is_sorted_numerically_in_canonical_form():
    p = _full()
    p["rq2"]["delta_sensitivity"] = [0.1, 0.02, 0.005, 1]
    got = sp.validate_stats_plan(p).to_dict()["rq2"]["delta_sensitivity"]
    assert got == [0.005, 0.02, 0.1, 1.0] and all(isinstance(x, float) for x in got)


@pytest.mark.parametrize("bad, match", [
    ([], "non vuota"),
    ([0.0], None),
    ([-0.02], None),
    ([0.02, 0.02], "duplicat"),
    ([0.02, 1 / 50], "duplicat"),              # stesso float dopo la normalizzazione
    ([0.05], "rq2.delta"),                     # uguale a rq2.delta
    ([0.02, 0.05, 0.1], "rq2.delta"),
    ([True], None),                            # bool mai numero
    (["0.02"], None),
    (0.02, "lista"),
    ([float("nan")], None),
    ([float("inf")], None),
], ids=str)
def test_delta_sensitivity_rejections(bad, match):
    p = _full()
    p["rq2"]["delta_sensitivity"] = bad
    _err(p, match)


def test_delta_sensitivity_follows_rq2_delta():
    p = _full()
    p["rq2"]["delta"] = 0.02
    _err(p, "rq2.delta")
    p["rq2"]["delta_sensitivity"] = [0.05, 0.10]
    assert sp.validate_stats_plan(p).to_dict()["rq2"]["delta_sensitivity"] == [0.05, 0.1]


def test_delta_sensitivity_does_not_change_m_nor_ci_level():
    a, b = sp.validate_stats_plan(_plan()), sp.validate_stats_plan(_full())
    assert (a.m, a.ci_level) == (b.m, b.ci_level)


# ---------------------------------------------------------------- rq1a.metric_concordance
def test_concordance_metrics_are_higher_is_better_and_not_diagnostic():
    assert set(sp.CONCORDANCE_METRICS) == set(dc.HIGHER_IS_BETTER)
    assert not set(sp.CONCORDANCE_METRICS) & set(ts.FREE_DIAGNOSTIC_METRICS)
    assert set(sp.CONCORDANCE_METRICS) <= set(ts.FREE_METRICS) | set(ts.THR_METRICS)


def test_metric_tables_are_disjoint():
    assert not set(ts.FREE_METRICS) & set(ts.THR_METRICS)
    assert sp.metric_table("ap_norm") == "free" and sp.metric_table("f1") == "thr"


def test_concordance_normalized_form():
    c = sp.validate_stats_plan(_full()).to_dict()["rq1a"]["metric_concordance"]
    assert c["metrics"] == ["ap_norm", "f1", "roc_auc", "vus_pr"]
    assert c["threshold"] == STATIC98 and c["reference"] == _pca()
    assert len(c["models"]) == 4


@pytest.mark.parametrize("metrics, match", [
    (["ap_norm"], "almeno 2"),
    (["ap_norm", "ap"], "stesso ranking"),
    (["ap_over_p", "ap", "roc_auc"], "stesso ranking"),
    (["ap_norm", "fpr"], None),                         # più basso è meglio
    (["ap_norm", "detection_delay"], None),
    (["ap_norm", "false_alarms_per_1440"], None),
    (["ap_norm", "best_f1_oracle"], None),              # diagnostica (D-34)
    (["ap_norm", "ap_norm"], "duplicat"),
    ([], None),
], ids=str)
def test_concordance_metric_rejections(metrics, match):
    p = _full()
    p["rq1a"]["metric_concordance"]["metrics"] = metrics
    _err(p, match)


def test_threshold_required_with_a_thr_metric_and_null_without():
    p = _full()
    p["rq1a"]["metric_concordance"]["threshold"] = None
    _err(p, "obbligatoria")
    p = _full()
    p["rq1a"]["metric_concordance"]["metrics"] = ["ap_norm", "roc_auc", "vus_pr"]
    _err(p, "null senza metriche")
    p["rq1a"]["metric_concordance"]["threshold"] = None
    assert sp.validate_stats_plan(p).to_dict()["rq1a"]["metric_concordance"]["threshold"] is None


@pytest.mark.parametrize("thr", [{"policy": "oracle"}, {"policy": "roll_quantile", "level": 99.0, "n_past": 720},
                                 {"policy": "static_pct", "level": 98.0, "n_past": 720},
                                 {"policy": "static_pct"}, {"policy": "static_pct", "level": 100.5}], ids=str)
def test_threshold_is_static_only(thr):
    p = _full()
    p["rq1a"]["metric_concordance"]["threshold"] = thr
    _err(p)


def test_models_need_two_and_one_triple_per_model():
    p = _full()
    p["rq1a"]["metric_concordance"]["models"] = [_pca()]
    _err(p, "almeno 2")
    p = _full()
    other = dict(_conv(), sensor_agg="max")
    p["rq1a"]["metric_concordance"]["models"].append(other)
    _err(p, "una sola terna")


def test_reference_must_be_one_of_the_models():
    p = _full()
    p["rq1a"]["metric_concordance"]["reference"] = dict(_pca(), sensor_agg="max")
    _err(p, "reference")


def test_rq2_models_keep_the_rq2_triple():
    p = _full()
    p["rq1a"]["metric_concordance"]["models"][1] = dict(_conv(), sensor_agg="max")
    _err(p, "terna di rq2")
    p = _full()                                        # senza rq2 il controllo non si applica (rq3 richiede rq2)
    p["rq2"], p["rq3"] = None, None
    p["rq1a"]["metric_concordance"]["models"][1] = dict(_conv(), sensor_agg="max")
    sp.validate_stats_plan(p)


def test_descriptive_baselines_and_untrained_are_refused():
    p = _full()
    p["rq1a"]["metric_concordance"]["models"].append(_untr())
    _err(p, "descriptive_baselines|non addestrati")
    p = _full()
    p["descriptive_baselines"].append({"model": "lstm_autoencoder", "config_id": _lstm()["config_id"]})
    p["rq2"]["family"] = [_conv()]
    p["rq4"]["models"] = [_pca(), _conv()]
    _err(p, "baseline descrittiva")


def test_random_baseline_is_not_a_model():
    p = _full()
    p["rq1a"]["metric_concordance"]["models"].append(
        {"model": "random_baseline", "config_id": "random_baseline", "window_time_agg": "none",
         "sensor_agg": "native", "normalizer": "none"})
    _err(p)


def test_forecaster_has_last_so_it_is_admitted():
    p = _full()
    fc = {"model": "lstm_forecaster", "config_id": "5123456789ab", "window_time_agg": "last", "sensor_agg": "mean",
          "normalizer": "std"}
    p["rq1a"]["metric_concordance"]["models"].append(fc)
    sp.validate_stats_plan(p)


# ---------------------------------------------------------------- rifiuti sistematici sul sottoalbero nuovo
CONC = ("rq1a", "metric_concordance")


@pytest.mark.parametrize("path", [x for x in _mapping_paths(_full()) if x[:2] == CONC], ids=str)
def test_removing_any_concordance_key_is_rejected(path):
    for k in list(_get(_full(), path)):
        p = _full()
        del _get(p, path)[k]
        _err(p)


@pytest.mark.parametrize("path", [x for x in _mapping_paths(_full()) if x[:2] == CONC], ids=str)
def test_unknown_concordance_key_is_rejected(path):
    p = _full()
    _get(p, path)["zzz_unknown"] = 1
    _err(p)


@pytest.mark.parametrize("path", [x for x in _leaf_paths(_full()) if x[:2] in (CONC, ("rq2", "delta_sensitivity"))],
                         ids=str)
def test_wrong_type_of_any_new_leaf_is_rejected(path):
    p = _full()
    old = _get(p, path)
    _set(p, path, 123 if isinstance(old, str) else "x")
    _err(p)


@pytest.mark.parametrize("mut", [
    lambda c: c.update(metrics=["ap_norm", "roc_auc"], threshold=None),
    lambda c: c.update(threshold={"policy": "static_pct", "level": 99.0}),
    lambda c: c.update(models=[_pca(), _conv()]),
    lambda c: c.update(reference=_conv()),
], ids=["metrics", "threshold", "models", "reference"])
def test_each_concordance_change_changes_the_hash(mut):
    h = sp.stats_plan_sha256(sp.validate_stats_plan(_full()))
    p = _full()
    mut(p["rq1a"]["metric_concordance"])
    assert sp.stats_plan_sha256(sp.validate_stats_plan(p)) != h


def test_validation_with_new_keys_is_pure(monkeypatch):
    import builtins
    sp.validate_stats_plan(_full())

    def no_io(*a, **k):
        raise AssertionError("la validazione del piano non deve aprire file")
    monkeypatch.setattr(builtins, "open", no_io)
    sp.validate_stats_plan(_full())


def test_fixed_concordance_conditions():
    assert sp.FIXED["concordance"] == {"scenario": "primary", "ts_agg": "last", "pa": False}
