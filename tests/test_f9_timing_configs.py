"""
F9 passo 6, stadio 1 (piano approvato il 2026-11-30, sezione F9 di ``piano_operativo.md``): misura della durata di
``analyze`` con e senza soglie mobili sui fit di V1 di F8.

Sui file veri del repository (sola lettura di config: nessun dato, nessuno store): l'esperimento
``configs/experiments/timing/f9_timing_v1.yaml`` differisce da V1 solo per il nome e ha gli stessi ``fit_key`` (nessun
fit nuovo); i due piani ``configs/analysis/timing_*.yaml`` sono validi, identici salvo le soglie mobili, con i livelli
provvisori dichiarati (solo per la misura, D-42 APERTA) e PA solo su soglia statica e oracolo.
"""

from pathlib import Path

import pytest
import yaml

from src.pipeline.fit_plan import plan_tasks
from src.tuning import grid as tg
from src.utils.analysis_plan import load_analysis_plan, plan_sha256
from src.utils.config import config_sha256, load_experiment

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "configs" / "experiments" / "protocol_switch_dev" / "v1_canonical.yaml"
TIMING = ROOT / "configs" / "experiments" / "timing" / "f9_timing_v1.yaml"
PLAN_NO = ROOT / "configs" / "analysis" / "timing_no_rolling.yaml"
PLAN_WITH = ROOT / "configs" / "analysis" / "timing_with_rolling.yaml"
ROLLING_LEVELS = ((99.0, 720), (99.0, 1440), (99.5, 720), (99.5, 1440))     # forma normalizzata (ordinata)


@pytest.fixture(scope="module")
def cfgs():
    return load_experiment(V1), load_experiment(TIMING)


def _tasks(cfg):
    dvs = {m: f"dv-{m}" for m in cfg.data.machines}      # data_version fittizia, uguale per i due esperimenti
    return {(t.machine, t.model, t.seed): t for t in plan_tasks(cfg, cfg.data.machines, dvs)}


# ------------------------------------------------------------------ esperimento
def test_only_the_name_differs_from_v1():
    a, b = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in (V1, TIMING))
    assert sorted(k for k in a if a[k] != b[k]) == ["experiment"]
    assert {**a["experiment"], "name": None} == {**b["experiment"], "name": None}
    assert (a["experiment"]["name"], b["experiment"]["name"]) == ("protocol_switch_dev_v1_canonical", "f9_timing_v1")
    assert b["experiment"]["kind"] == "exploratory"


def test_same_fit_keys_and_payloads_as_v1(cfgs):
    v1, timing = cfgs
    a, b = _tasks(v1), _tasks(timing)
    assert len(a) == 114 and set(a) == set(b)           # nessun fit nuovo: 114 fit di V1 riusati
    for k in a:
        assert a[k].fit_key == b[k].fit_key, k
        assert a[k].payload == b[k].payload, k
    assert config_sha256(v1) != config_sha256(timing)  # esperimento distinto (il nome entra in config_sha256)


def test_only_dev_machines(cfgs):
    assert tuple(cfgs[1].data.machines) == tuple(tg.load_dev_machines())


# ------------------------------------------------------------------ piani
def test_plans_are_identical_except_rolling_thresholds():
    no, with_ = load_analysis_plan(PLAN_NO).to_dict(), load_analysis_plan(PLAN_WITH).to_dict()
    for d in (no, with_):
        d["thresholds"].pop("roll_quantile")
        d["thresholds"].pop("roll_robust_z")
    assert no == with_
    assert plan_sha256(load_analysis_plan(PLAN_NO)) != plan_sha256(load_analysis_plan(PLAN_WITH))


def test_declared_provisional_levels():
    no, with_ = load_analysis_plan(PLAN_NO), load_analysis_plan(PLAN_WITH)
    assert no.roll_quantile == no.roll_robust_z == ()
    assert with_.roll_quantile == with_.roll_robust_z == ROLLING_LEVELS
    assert all(n != 2880 for _, n in with_.roll_quantile + with_.roll_robust_z)    # nota del 2026-11-10 su D-42
    for p in (no, with_):
        assert p.scenarios == ("primary", "test_context")
        assert p.window_time_aggs == ("last", "mean")
        assert len(p.scorings) == 7
        assert p.ts_aggs == ("last", "max", "mean")
        assert p.static_pct == (98.0, 99.5) and p.oracle is True
        assert p.legacy_export is None


def test_pa_only_on_static_and_oracle():
    # RQ1b ha pa falso (D-73); RQ1a combina PA con statica e oracolo (D-25): niente PA sulle soglie mobili
    for path in (PLAN_NO, PLAN_WITH):
        assert set(load_analysis_plan(path).pa) == {"static_pct", "oracle"}
