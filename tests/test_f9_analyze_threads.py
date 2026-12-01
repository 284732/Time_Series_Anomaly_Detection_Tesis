"""
Thread del run di analisi (nota del 2026-12-01 su D-72, alternativa C; F9 passo 6).

All'avvio di ogni run di analisi ``provenance.thread_info()`` (stessi campi e valori di ``provenance.environment``) va
in una riga INFO di ``run.log`` e, a fine run, in ``run.json`` (chiave ``threads``); mai in ``analysis.json`` né
nell'``analysis_id`` (golden di F6 e F7 invariati: ``tests/test_f6_analyze_golden.py`` resta il controllo delle
uscite). Dati sintetici in ``tmp_path`` (D-16).
"""

import json

import pytest

from src.pipeline import analyze as an
from src.pipeline import fit as fitmod
from src.pipeline.store import Store
from src.utils import analysis_plan as ap
from src.utils import provenance
from tests.fixtures.datasets import SYNTH_DEV, write_synth_dataset
from tests.fixtures.f5 import synth_spec
from tests.fixtures.git_repo import make_repo

DEV = SYNTH_DEV[0]
PLAN = {"scenarios": ["primary"], "window_time_aggs": ["last"],
        "scorings": [{"sensor_agg": "mean", "normalizer": "std"}], "ts_aggs": ["last"],
        "thresholds": {"static_pct": [98.0], "roll_quantile": [], "roll_robust_z": [], "oracle": False},
        "pa": []}
FAKE = {"torch_num_threads": 99, "torch_num_interop_threads": 98, "threadpools": [], "thread_env": {}}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("f9_threads")
    paths = write_synth_dataset(root / "synth")
    return {"data": paths["data"], "datasets_dir": paths["spec"].parent, "repo": make_repo(root / "repo")}


def _spec(tmp_path, env, name="store"):
    spec = synth_spec(str(env["data"]), str(tmp_path / name), seeds=(42,), run_models=("input_norm",))
    spec["data"]["machines"] = [DEV]
    fitmod.run_fit(spec, datasets_dir=env["datasets_dir"], repo_root=env["repo"])
    return spec


def _analyze(env, spec):
    return an.run_analysis(spec, dict(PLAN), datasets_dir=env["datasets_dir"], repo_root=env["repo"])


def _thread_lines(run_dir):
    text = (run_dir / "run.log").read_text(encoding="utf-8")
    return [ln.split(an.THREADS_LOG_PREFIX, 1)[1].strip() for ln in text.splitlines() if an.THREADS_LOG_PREFIX in ln]


# ------------------------------------------------------------------ provenance
def test_thread_info_has_the_same_fields_and_values_as_environment():
    info = provenance.thread_info()
    assert tuple(info) == provenance.THREAD_FIELDS
    env = provenance.environment()
    assert info == {k: env[k] for k in provenance.THREAD_FIELDS}


# ------------------------------------------------------------------ run riuscito
def test_completed_run_records_threads_in_run_json_and_run_log(env, tmp_path):
    spec = _spec(tmp_path, env)
    rep = _analyze(env, spec)
    run_json = json.loads((rep.run_dir / an.RUN_JSON).read_text(encoding="utf-8"))
    assert run_json[an.THREADS_KEY] == provenance.thread_info()
    (line,) = _thread_lines(rep.run_dir)
    assert json.loads(line) == run_json[an.THREADS_KEY]
    # fuori da analysis.json e dall'ambiente dell'analysis_id
    aj_text = (rep.analysis_dir / "analysis.json").read_text(encoding="utf-8")
    assert all(k not in aj_text for k in provenance.THREAD_FIELDS) and an.THREADS_KEY not in json.loads(aj_text)
    assert json.loads(aj_text)["components"]["environment"] == ap.analysis_environment()


def test_analysis_id_does_not_depend_on_threads(env, tmp_path, monkeypatch):
    a = _analyze(env, _spec(tmp_path, env, "store_a"))
    monkeypatch.setattr(provenance, "thread_info", lambda: dict(FAKE))
    b = _analyze(env, _spec(tmp_path, env, "store_b"))
    assert a.analysis_id == b.analysis_id
    assert json.loads((b.run_dir / an.RUN_JSON).read_text(encoding="utf-8"))[an.THREADS_KEY] == FAKE
    assert json.loads((a.run_dir / an.RUN_JSON).read_text(encoding="utf-8"))[an.THREADS_KEY] != FAKE


# ------------------------------------------------------------------ run fallito
def test_failed_run_has_the_threads_line_in_run_log(env, tmp_path, monkeypatch):
    spec = _spec(tmp_path, env)

    def boom(*args, **kwargs):
        raise RuntimeError("guasto simulato")

    monkeypatch.setattr(an, "_tables", boom)
    with pytest.raises(RuntimeError, match="guasto simulato"):
        _analyze(env, spec)
    store = Store(spec["paths"]["store_root"])
    rows = [r for r in store.read_registry() if r["stage"] == an.STAGE]
    assert [r["status"] for r in rows] == ["started", "failed"]
    (run_dir,) = [p for p in (store.root / "runs").glob(f"*/*/{rows[0]['run_id']}")]
    assert not (run_dir / an.RUN_JSON).exists()
    (line,) = _thread_lines(run_dir)
    assert json.loads(line) == provenance.thread_info()
