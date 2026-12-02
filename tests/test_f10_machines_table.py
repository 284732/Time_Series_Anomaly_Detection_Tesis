"""
F10 passo 3: tabella ``machines`` nello stadio di analisi (D-43; note del passo 3 su D-43 e D-72). Dati sintetici in
``tmp_path`` (D-16), solo PCA.

  * una riga per macchina, schema valido, conteggio e costanti in ``analysis.json``;
  * valori uguali alla funzione pura sugli stessi dati; celle = regione ``primary`` delle metriche;
  * ``official`` e ``official_tau0`` sintetici (differiscono solo per ``min_range``): valori identici;
  * indipendenza dal piano e dalle label (label permutate: metriche diverse, ``machines`` identica);
  * ``legacy2``: righe con ``split_mode`` e taglio storico.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from src.data.manifest import build_manifest, load_dataset_spec
from src.data.segments import segment_bounds
from src.pipeline import analyze as an
from src.pipeline import data_descriptors as dd
from src.pipeline import fit as fitmod
from src.pipeline.store import Store
from src.utils.schema import SplitConfig
from tests.fixtures.datasets import write_synth_dataset
from tests.fixtures.f5 import synth_spec
from tests.fixtures.git_repo import make_repo

ID_COLUMNS = ("analysis_id",)


def small_plan(pct=98.0, sensor_agg="mean"):
    return {"scenarios": ["primary"], "window_time_aggs": ["last"],
            "scorings": [{"sensor_agg": sensor_agg, "normalizer": "none"}], "ts_aggs": ["last"],
            "thresholds": {"static_pct": [pct], "roll_quantile": [], "roll_robust_z": [], "oracle": False},
            "pa": []}


def _spec(paths, store, name, mode="split3", min_range=0.02):
    s = synth_spec(str(paths["data"]), str(store), mode=mode, step=1, seeds=[42], run_models=("pca",))
    s["experiment"]["name"] = name
    s["preprocessing"]["min_range"] = min_range
    return s


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("f10_machines")
    paths = write_synth_dataset(root / "synth")
    repo = make_repo(root / "repo")
    specs = {"tau02": _spec(paths, root / "store", "f10_tau02"),
             "tau0": _spec(paths, root / "store", "f10_tau0", min_range=0.0),
             "legacy2": _spec(paths, root / "store", "f10_legacy2", mode="legacy2")}
    for s in specs.values():
        fitmod.run_fit(copy.deepcopy(s), datasets_dir=paths["spec"].parent, repo_root=repo, allow_eval_machines=True)
    return {"paths": paths, "repo": repo, "specs": specs, "store": Store(root / "store")}


def analyze(env, which, plan):
    return an.run_analysis(copy.deepcopy(env["specs"][which]), plan, datasets_dir=env["paths"]["spec"].parent,
                           repo_root=env["repo"], allow_eval_machines=True)


@pytest.fixture(scope="module")
def runs(env):
    return {k: analyze(env, k, small_plan()) for k in ("tau02", "tau0", "legacy2")}


def _table(env, report, name="machines"):
    return env["store"].read_table(report.analysis_dir, name)


def _values(df):
    return df.drop(columns=list(ID_COLUMNS)).reset_index(drop=True)


def _manifest(env):
    return build_manifest(load_dataset_spec(env["paths"]["spec"]), env["paths"]["data"])


def test_one_row_per_machine_and_analysis_json(env, runs):
    import json
    rep = runs["tau02"]
    m = _table(env, rep)
    machines = list(env["specs"]["tau02"]["data"]["machines"])
    assert sorted(m["machine"]) == sorted(_manifest(env).resolve(machines))
    assert set(m["analysis_id"]) == {rep.analysis_id}
    aj = json.loads((rep.analysis_dir / "analysis.json").read_text(encoding="utf-8"))
    assert aj["outputs"]["tables"]["machines"] == len(m) == rep.counts["machines"]
    assert {k: aj["constants"][k] for k in dd.CONSTANTS} == dd.CONSTANTS
    assert set(m["split_mode"]) == {"split3"} and set(m["d_eff_status"]) == {"defined"}


def test_values_equal_the_pure_function_on_the_same_data(env, runs):
    m = _table(env, runs["tau02"]).set_index("machine")
    man = _manifest(env)
    cfg = env["specs"]["tau02"]
    split = SplitConfig("split3", None, tuple(cfg["split"]["fractions"]))
    w, step = cfg["windows"]["window_size"], cfg["windows"]["step"]
    for machine in m.index:
        train, test, _ = man.load(machine)
        d = dd.machine_descriptors(train, test, segment_bounds(len(train), len(test), split, w), w, step).as_dict()
        row = m.loc[machine]
        for k, v in d.items():
            assert (pd.isna(row[k]) and v is None) or row[k] == v, (machine, k)


def test_cells_match_the_primary_region_of_free(env, runs):
    rep = runs["tau02"]
    m = _table(env, rep).set_index("machine")
    free = _table(env, rep, "free")
    pts = free[free["scenario"] == "primary"].groupby("machine")["n_eval_points"].unique()
    for machine, row in m.iterrows():
        assert list(pts[machine]) == [row["n_test_cells"] // row["n_sensors"]]
        assert row["n_test_cells"] % row["n_sensors"] == 0


def test_tau0_experiment_has_the_same_descriptors(env, runs):
    a, b = _table(env, runs["tau02"]), _table(env, runs["tau0"])
    assert runs["tau02"].analysis_id != runs["tau0"].analysis_id
    pd.testing.assert_frame_equal(_values(a), _values(b))


def test_plan_does_not_change_the_descriptors(env, runs):
    other = analyze(env, "tau02", small_plan(pct=97.0, sensor_agg="max"))
    assert other.analysis_id != runs["tau02"].analysis_id
    pd.testing.assert_frame_equal(_values(_table(env, other)), _values(_table(env, runs["tau02"])))


def test_labels_do_not_enter_the_descriptors(env, runs, monkeypatch):
    real = an._load_machine

    def permuted(manifest, machine):
        train, test, labels = real(manifest, machine)
        return train, test, np.roll(labels, len(labels) // 3)

    monkeypatch.setattr(an, "_load_machine", permuted)
    rep = analyze(env, "tau02", small_plan(pct=96.0))      # altro piano: l'id non collide con quello di base
    pd.testing.assert_frame_equal(_values(_table(env, rep)), _values(_table(env, runs["tau02"])))
    keys = ["machine", "fit_key", "scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg", "metric"]
    base = _table(env, runs["tau02"], "free").set_index(keys)["value"]
    perm = _table(env, rep, "free").set_index(keys)["value"]
    assert not np.allclose(base.sort_index().to_numpy(), perm.sort_index().to_numpy(), equal_nan=True)


def test_legacy2_rows_use_the_historical_cut(env, runs):
    m = _table(env, runs["legacy2"]).set_index("machine")
    assert set(m["split_mode"]) == {"legacy2"}
    man = _manifest(env)
    cfg = env["specs"]["legacy2"]
    split = SplitConfig("legacy2", cfg["split"]["val_ratio"], None)
    for machine, row in m.iterrows():
        train, test, _ = man.load(machine)
        assert row["n_fit_points"] == len(segment_bounds(len(train), len(test), split,
                                                         cfg["windows"]["window_size"]).fit)
