"""
F10 passo 5: c0 per modello su dati sintetici (fit → analyze → ingressi → RQ2 e RQ1b), nota del passo 5 su D-73.

  * blocco ``free`` / ``ap_norm`` con preproc = esperimento primario, ``delta_reference`` = riferimento di rq2 e modello
    della famiglia: Δ(c0) per macchina coincide con il Δ di RQ2;
  * stesso blocco sulla tabella ``thr`` (f1): non coincide (metrica diversa);
  * blocco in forma comune accanto alla mappa: invariato rispetto al piano senza mappa.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from src.stats import aggregate as agg
from src.stats import filters as flt
from src.stats import inputs as si
from src.stats import plan as sp
from src.stats import rq1, rq2
from tests.fixtures.stats_report import INORM_TRIPLE, MAP_BLOCK, build_analyses, report_plan

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return build_analyses(tmp_path_factory.mktemp("f10_c0"))


def _compute(env, raw, monkeypatch):
    plan = sp.validate_stats_plan(raw)
    monkeypatch.chdir(env["root"])
    inputs = si.load_inputs(plan, [(copy.deepcopy(env["specs"][e]), env["aids"][e]) for e in env["order"]],
                            datasets_dir=env["paths"]["spec"].parent)
    filtered = flt.apply_filters(inputs)
    mt = agg.machine_table(filtered, plan)
    return plan, rq2.assemble_rq2(plan, filtered, mt), rq1.assemble_rq1(plan, mt, "rq1b")


def _c0_delta(block, model, reference):
    pv = block.c0_rows.pivot_table(index="machine", columns="model", values="value_mean", aggfunc="first")
    return (pv[model] - pv[reference]).sort_index()


def test_delta_c0_equals_the_rq2_delta_in_the_free_block(env, monkeypatch):
    plan, r2, r1 = _compute(env, report_plan(env), monkeypatch)
    b = r1.blocks[MAP_BLOCK]
    assert b.c0_form == "per_model"
    d = r2.deltas
    d = d[(d["model"] == "input_norm") & (d["status"] == "included")].set_index("machine")["delta"].sort_index()
    got = _c0_delta(b, "input_norm", "pca")
    common = sorted(set(d.index) & set(got.index))
    assert len(common) >= 10
    np.testing.assert_array_equal(got.loc[common].to_numpy(), d.loc[common].to_numpy())


def test_delta_c0_differs_in_a_thr_block(env, monkeypatch):
    raw = report_plan(env)
    blk = next(b for b in raw["rq1b"]["blocks"] if b["name"] == MAP_BLOCK)
    blk["table"], blk["metric"] = "thr", "f1"
    blk["factors"]["threshold"] = [{"policy": "static_pct", "level": 98.0}]
    blk["tau_reference"]["threshold"] = {"policy": "static_pct", "level": 98.0}
    plan, r2, r1 = _compute(env, raw, monkeypatch)
    d = r2.deltas
    d = d[(d["model"] == "input_norm") & (d["status"] == "included")].set_index("machine")["delta"].sort_index()
    got = _c0_delta(r1.blocks[MAP_BLOCK], "input_norm", "pca")
    common = sorted(set(d.index) & set(got.index))
    assert not np.array_equal(got.loc[common].to_numpy(), d.loc[common].to_numpy())


def test_common_block_is_unchanged_by_the_map_block(env, monkeypatch):
    raw = report_plan(env)
    _, _, with_map = _compute(env, raw, monkeypatch)
    raw2 = copy.deepcopy(raw)
    raw2["rq1b"]["blocks"] = [b for b in raw2["rq1b"]["blocks"] if b["name"] != MAP_BLOCK]
    _, _, without = _compute(env, raw2, monkeypatch)
    a, b = with_map.blocks["design"], without.blocks["design"]
    for attr in ("tau", "tau_means", "inversions", "mean_inversions"):
        pd.testing.assert_frame_equal(getattr(a, attr), getattr(b, attr))
    assert a.c0_form == "common" and a.c0 == b.c0


def test_map_block_compares_every_uniform_configuration(env, monkeypatch):
    _, _, r1 = _compute(env, report_plan(env), monkeypatch)
    common, per_model = r1.blocks["design"], r1.blocks[MAP_BLOCK]
    assert len(set(per_model.tau["config"])) == len(set(common.tau["config"])) + 1
    assert INORM_TRIPLE["sensor_agg"] in per_model.c0
