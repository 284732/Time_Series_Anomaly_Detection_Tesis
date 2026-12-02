"""
F10 passo 5: c0 composto (opzione B) nei blocchi di RQ1b e c0 come tabella propria in ``ranking`` (nota del passo 5 su
D-73). Tabella per macchina costruita a mano; τ-b e inversioni confrontati con un calcolo diretto.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from src.stats import ranking as rk
from src.stats import rq1

S1 = {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "none"}
S2 = {"window_time_agg": "mean", "sensor_agg": "max", "normalizer": "std"}
MODELS = {"pca": "aaaaaaaaaaaa", "input_norm": "bbbbbbbbbbbb", "conv_autoencoder": "cccccccccccc"}
OWN = {"pca": S1, "input_norm": S2, "conv_autoencoder": S1}          # c0 per modello
MACHINES = [f"m{i}" for i in range(1, 7)]
GROUP = {m: str(1 + i // 2) for i, m in enumerate(MACHINES)}


def _mt(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m, (model, cid), (k, s) in itertools.product(MACHINES, MODELS.items(), enumerate((S1, S2))):
        rows.append({"unit": "rq1b/d", "model_role": "reference" if model == "pca" else "compared", "machine": m,
                     "group": GROUP[m], "value_mean": float(rng.uniform()), "experiment": "e1", "model": model,
                     "config_id": cid, **s})
    return pd.DataFrame(rows)


def _block(scoring_ref):
    return {"name": "d", "table": "free", "metric": "ap_norm",
            "models": [{"model": m, "config_id": c} for m, c in MODELS.items()],
            "factors": {"scoring": [S1, S2], "preproc": ["e1"]},
            "tau_reference": {"scoring": scoring_ref, "preproc": "e1"},
            "delta_reference": {"model": "pca", "config_id": MODELS["pca"]}}


def _map():
    return [{"model": m, "config_id": MODELS[m], **OWN[m]} for m in sorted(MODELS)]


def _value(mt, machine, model, s):
    sel = (mt["machine"] == machine) & (mt["model"] == model) & (mt["window_time_agg"] == s["window_time_agg"]) & \
          (mt["sensor_agg"] == s["sensor_agg"]) & (mt["normalizer"] == s["normalizer"])
    return float(mt.loc[sel, "value_mean"].iloc[0])


# ------------------------------------------------------------------ c0 composto
def test_c0_rows_take_each_model_at_its_own_triple():
    mt = _mt()
    b = rq1._block("rq1b", _block(_map()), mt, "total")
    assert b.c0_form == "per_model" and b.c0_scoring == _map()
    got = {(r.machine, r.model): r.value_mean for r in b.c0_rows.itertuples()}
    assert len(got) == len(MACHINES) * len(MODELS)
    for m in MACHINES:
        for model in MODELS:
            assert got[(m, model)] == _value(mt, m, model, OWN[model])


def test_defect_c0_with_the_reference_triple_for_everyone_is_detected():
    mt = _mt()
    b = rq1._block("rq1b", _block(_map()), mt, "total")
    wrong = {(m, model): _value(mt, m, model, S1) for m in MACHINES for model in MODELS}
    got = {(r.machine, r.model): r.value_mean for r in b.c0_rows.itertuples()}
    assert got != wrong                               # input_norm è a S2 in c0


def test_with_the_map_every_uniform_configuration_is_compared():
    b = rq1._block("rq1b", _block(_map()), _mt(), "total")
    assert len(set(b.tau["config"])) == 2             # S1 e S2: nessuna coincide con c0
    assert len(b.tau) == 2 * len(MACHINES)
    assert b.c0 not in set(b.tau["config"])


def test_common_form_still_excludes_c0_from_the_others():
    b = rq1._block("rq1b", _block(S1), _mt(), "total")
    assert b.c0_form == "common" and b.c0_scoring is None
    assert len(set(b.tau["config"])) == 1 and len(b.tau) == len(MACHINES)


def test_tau_and_inversions_match_a_direct_computation():
    mt = _mt(3)
    b = rq1._block("rq1b", _block(_map()), mt, "total")
    models = sorted(MODELS)
    for s in (S1, S2):
        cfg = next(c for c in set(b.tau["config"]) if f'"sensor_agg":"{s["sensor_agg"]}"' in c)
        for m in MACHINES:
            x = [_value(mt, m, mod, OWN[mod]) for mod in models]
            y = [_value(mt, m, mod, s) for mod in models]
            want = kendalltau(x, y, variant="b").statistic
            got = b.tau[(b.tau["config"] == cfg) & (b.tau["machine"] == m)]["tau_b"].iloc[0]
            assert got == pytest.approx(want, abs=0, rel=0)
        for mod in ("conv_autoencoder", "input_norm"):
            inv = b.inversions[(b.inversions["model"] == mod) & (b.inversions["config"] == cfg)].iloc[0]
            n_inv = sum(1 for m in MACHINES
                        if np.sign(_value(mt, m, mod, OWN[mod]) - _value(mt, m, "pca", S1))
                        * np.sign(_value(mt, m, mod, s) - _value(mt, m, "pca", s)) < 0)
            assert inv["n_inverted"] == n_inv


def test_map_label_is_distinct_and_declares_the_map():
    b = rq1._block("rq1b", _block(_map()), _mt(), "total")
    assert '"model":"input_norm"' in b.c0 and b.c0.startswith("scoring=[")


# ------------------------------------------------------------------ ranking: c0 come tabella propria
def _ranking_df(seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"config": c, "machine": m, "model": mod, "value_mean": float(rng.uniform())}
            for c in ("c0", "a", "b") for m in ("m1", "m2", "m3") for mod in ("x", "y", "z")]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("fn", ["tau_by_machine", "tau_of_means"])
def test_label_and_table_forms_agree(fn):
    df = _ranking_df()
    by_label = getattr(rk, fn)(df, "c0")
    by_table = getattr(rk, fn)(df[df["config"] != "c0"], df[df["config"] == "c0"])
    pd.testing.assert_frame_equal(by_label, by_table)


@pytest.mark.parametrize("fn", ["sign_inversions", "mean_delta_inversions"])
def test_label_and_table_forms_agree_for_inversions(fn):
    df = _ranking_df(1)
    by_label = getattr(rk, fn)(df, "c0", reference="x")
    by_table = getattr(rk, fn)(df[df["config"] != "c0"], df[df["config"] == "c0"], reference="x")
    pd.testing.assert_frame_equal(by_label, by_table)


def test_only_c0_configuration_gives_empty_outputs():
    df = _ranking_df()
    df = df[df["config"] == "c0"]
    assert rk.tau_by_machine(df, "c0").empty and rk.tau_of_means(df, "c0").empty
    assert rk.sign_inversions(df, "c0", reference="x").empty
    mi = rk.mean_delta_inversions(df, "c0", reference="x")
    assert list(mi["n_configs"]) == [0, 0] and mi["share_configs_inverted"].isna().all()


def test_c0_table_with_other_models_is_refused():
    df = _ranking_df()
    c0 = df[(df["config"] == "c0") & (df["model"] != "z")]
    with pytest.raises(rk.RankingError):
        rk.tau_by_machine(df[df["config"] != "c0"], c0)
