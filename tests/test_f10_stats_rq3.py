"""
F10 passo 5: RQ3 con i quattro descrittori di D-43 (note del passo 5 su D-43 e D-73). Assemblaggio puro su tabelle
costruite a mano.

  * correlazioni Δ–descrittore = membri × descrittori; matrice tra descrittori = 6 coppie (i < j), descrittive;
  * C2: una macchina ``undefined_zero_trace`` esce solo dalle correlazioni con ``d_eff`` ed è contata;
  * P2: un gruppo sotto ``min_machines_per_group`` dopo l'esclusione rende non calcolabile solo quella riga;
  * prove di difetto: esclusione da tutte le correlazioni, ``d_eff`` nullo trattato come 0.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.stats import descriptors as ds
from src.stats import plan as sp
from src.stats import rq3
from tests import test_f7_plan as tp

DESC4 = ["prevalence", "n_events", "q_out", "d_eff"]
GROUPS = {"1": 6, "2": 5, "3": 5}
MACHINES = [(f"m{g}-{i}", g) for g, n in GROUPS.items() for i in range(1, n + 1)]


def _plan(descriptors=DESC4, third_member=False):
    p = tp._plan()
    p["rq3"]["descriptors"] = list(descriptors)
    if third_member:
        p["rq2"]["family"].append({"model": "input_norm", "config_id": "5123456789ab", "window_time_agg": "last",
                                   "sensor_agg": "mean", "normalizer": "none"})
    return sp.validate_stats_plan(p)


def _tables(plan, seed=0, undefined=()):
    rng = np.random.default_rng(seed)
    mt = pd.DataFrame([{"unit": "rq2", "scenario": "primary", "machine": m, "group": g,
                        "prevalence": float(rng.uniform(0.01, 0.2)), "n_events": int(rng.integers(2, 30))}
                       for m, g in MACHINES])
    machines = pd.DataFrame([{"machine": m, "group": g, "q_out": float(rng.uniform(0, 0.1)),
                              "d_eff": float(rng.uniform(1, 20)), "d_eff_status": "defined"} for m, g in MACHINES])
    for m in undefined:
        machines.loc[machines["machine"] == m, ["d_eff", "d_eff_status"]] = [np.nan, "undefined_zero_trace"]
    family = plan.to_dict()["rq2"]["family"]
    deltas = pd.DataFrame([{**f, "machine": m, "group": g, "status": "included", "model_role": "compared",
                            "delta": float(rng.normal())} for f in family for m, g in MACHINES])
    return SimpleNamespace(status="computable", reason=None, deltas=deltas), mt, machines


def _run(plan, **kw):
    res2, mt, machines = _tables(plan, **kw)
    return rq3.assemble_rq3(plan, res2, mt, machines), (res2, mt, machines)


def _rows(r, kind="delta"):
    return r.rows[r.rows["kind"] == kind]


# ------------------------------------------------------------------ conteggi
def test_twelve_correlations_with_three_members_and_the_4x4_matrix():
    r, _ = _run(_plan(third_member=True))
    assert r.status == "computable"
    assert len(_rows(r)) == 12 and r.stats_json["n_correlations"] == 12
    pairs = _rows(r, "descriptor_pair")
    assert len(pairs) == 6
    assert {frozenset(x) for x in zip(pairs["descriptor"], pairs["descriptor_2"])} ==         {frozenset(x) for x in itertools.combinations(DESC4, 2)}
    assert "12 correlazioni" in r.stats_json["warnings"][0]


def test_descriptor_table_carries_the_data_descriptors():
    r, (_, _, machines) = _run(_plan())
    assert list(r.descriptors.columns) == ["machine", "group", "prevalence", "n_events", "q_out", "d_eff",
                                           "d_eff_status"]
    m = machines.set_index("machine")
    for row in r.descriptors.itertuples():
        assert row.q_out == m.loc[row.machine, "q_out"]


def test_table_descriptors_only_without_machines_as_before():
    plan = _plan(("prevalence", "n_events"))
    res2, mt, _ = _tables(plan)
    r = rq3.assemble_rq3(plan, res2, mt, None)
    assert list(r.descriptors.columns) == ["machine", "group", "prevalence", "n_events"]
    assert len(_rows(r, "descriptor_pair")) == 1


def test_data_descriptors_without_machines_are_an_error():
    plan = _plan()
    res2, mt, _ = _tables(plan)
    with pytest.raises(ds.DescriptorError, match="machines"):
        rq3.assemble_rq3(plan, res2, mt, None)


# ------------------------------------------------------------------ C2: esclusione per d_eff
def _with_d_eff(df):
    return (df["descriptor"] == "d_eff") | (df["descriptor_2"] == "d_eff")


def test_undefined_machine_leaves_only_the_d_eff_correlations_and_is_counted():
    plan = _plan()
    r, _ = _run(plan, undefined=("m1-1",))
    rows = r.rows
    hit = _with_d_eff(rows)
    assert hit.sum() == 2 + 3                        # 2 membri × d_eff + 3 coppie con d_eff
    assert (rows.loc[hit, "n"] == len(MACHINES) - 1).all() and (rows.loc[hit, "n_excluded_undefined"] == 1).all()
    assert (rows.loc[~hit, "n"] == len(MACHINES)).all() and (rows.loc[~hit, "n_excluded_undefined"] == 0).all()
    assert r.stats_json["undefined_descriptors"] == {"d_eff": ["m1-1"]}


def test_other_correlations_do_not_change_when_a_machine_is_undefined():
    """Difetto «macchina esclusa da tutte le correlazioni»: le righe senza d_eff resterebbero diverse."""
    plan = _plan()
    a, _ = _run(plan, seed=4)
    b, _ = _run(plan, seed=4, undefined=("m2-3",))
    keep = ~_with_d_eff(a.rows)
    pd.testing.assert_frame_equal(a.rows[keep].reset_index(drop=True), b.rows[~_with_d_eff(b.rows)].reset_index(drop=True))


def test_d_eff_correlation_uses_only_the_defined_machines():
    """Difetto «d_eff nullo trattato come 0»: il ρ_W differirebbe dal calcolo sulle sole macchine definite."""
    plan = _plan()
    r, (res2, _, machines) = _run(plan, seed=5, undefined=("m1-2",))      # gruppo da 6: resta sopra la soglia
    member = plan.to_dict()["rq2"]["family"][0]
    sub = res2.deltas[res2.deltas["model"] == member["model"]].sort_values("machine", kind="mergesort")
    m = machines.set_index("machine")
    keep = sub[sub["machine"] != "m1-2"]
    want = ds.correlate(m.loc[keep["machine"], "d_eff"].to_numpy(float), keep["delta"].to_numpy(float),
                        keep["group"].to_numpy(), 1 - plan.to_dict()["rq3"]["alpha"])
    got = r.rows[(r.rows["kind"] == "delta") & (r.rows["descriptor"] == "d_eff") &
                 (r.rows["model"] == member["model"])].iloc[0]
    assert got["rho_w"] == want["rho_w"] and got["n"] == want["n"]
    zero = m["d_eff"].fillna(0.0)
    wrong = ds.correlate(zero.loc[sub["machine"]].to_numpy(float), sub["delta"].to_numpy(float),
                         sub["group"].to_numpy(), 0.95)["rho_w"]
    assert got["rho_w"] != wrong


# ------------------------------------------------------------------ P2: soglia per singola correlazione
def test_group_below_threshold_after_exclusion_only_that_row():
    plan = _plan()                                   # min_machines_per_group = 5; i gruppi 2 e 3 hanno 5 macchine
    r, _ = _run(plan, undefined=("m2-1",))
    rows = r.rows
    hit = _with_d_eff(rows)
    assert (rows.loc[hit, "ci_status"] == "not_computable_group_size").all()
    assert rows.loc[hit, "rho_w"].isna().all() and rows.loc[hit, "lower"].isna().all()
    assert (rows.loc[~hit, "ci_status"] != "not_computable_group_size").all()
    assert rows.loc[~hit, "rho_w"].notna().all()
    assert r.status == "computable"


def test_ci_statuses_include_the_new_state():
    assert "not_computable_group_size" in ds.CI_STATUSES
