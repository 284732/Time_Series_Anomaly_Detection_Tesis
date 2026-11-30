"""
F9 passo 5: esperimenti 60/20/20 e 70/15/15 con le configurazioni selezionate (``src/tuning/split_variant.py``,
``scripts/make_split_experiments.py``; D-46, D-41, D-69).

Sui file veri del repository (sola lettura di config: nessun dato, nessuno store) e su varianti in memoria con prove
di difetto: file uguali al generatore, unica differenza nome e frazioni, modelli = selezionati + derived, fit_key
riusati nel 60/20/20 (famiglie tarate e input_norm) e nuovi per gli AE non addestrati e per tutto il 70/15/15.
"""

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.pipeline.fit_plan import plan_tasks
from src.tuning import grid as tg
from src.tuning import selection as sel
from src.tuning import split_variant as sv
from src.utils import schema
from src.utils.analysis_plan import load_analysis_plan
from src.utils.config import load_experiment, load_yaml_strict
from src.utils.schema import ConfigError

ROOT = Path(__file__).resolve().parents[1]
TDIR = ROOT / "configs" / "experiments" / "tuning"
V1 = ROOT / "configs" / "experiments" / "protocol_switch_dev" / "v1_canonical.yaml"
FILE_A, FILE_B = list(sv.SPLITS)


@pytest.fixture(scope="module")
def grid():
    return tg.load_grid()


@pytest.fixture(scope="module")
def plan():
    return load_analysis_plan(sv.DEFAULT_PLAN)


@pytest.fixture(scope="module")
def selected():
    return sv.load_selected()


@pytest.fixture(scope="module")
def cfgs():
    return {f: load_experiment(TDIR / f) for f in sv.SPLITS}


def _raw():
    return load_yaml_strict(sv.DEFAULT_SELECTED)


def _validate(raw, grid, plan, batch=64):
    return sv.validate_selected(raw, grid, sv.grid_sha256s(tg.DEFAULT_GRID), plan, batch)


def _tasks(cfg):
    dvs = {m: f"dv-{m}" for m in cfg.data.machines}      # data_version fittizia, uguale per tutti gli esperimenti
    return {(t.machine, t.model, t.seed): t.fit_key for t in plan_tasks(cfg, cfg.data.machines, dvs)}


# ------------------------------------------------------------------ file e contenuto
def test_generated_files_equal_generator_output():
    files = sv.generate()
    assert set(files) == {FILE_A, FILE_B}
    for name, text in files.items():
        assert (TDIR / name).read_text(encoding="utf-8") == text, name


def test_only_name_and_fractions_differ(cfgs):
    a, b = (yaml.safe_load((TDIR / f).read_text(encoding="utf-8")) for f in (FILE_A, FILE_B))
    assert sorted(k for k in a if a[k] != b[k]) == ["experiment", "split"]
    assert a["experiment"]["kind"] == b["experiment"]["kind"] == "exploratory"
    assert a["experiment"]["seeds"] == b["experiment"]["seeds"] == [42, 43, 44]
    assert a["split"] == {"mode": "split3", "fractions": [0.6, 0.2, 0.2]}
    assert b["split"] == {"mode": "split3", "fractions": [0.7, 0.15, 0.15]}
    assert [cfgs[f].name for f in (FILE_A, FILE_B)] == ["f9_split_60_20_20", "f9_split_70_15_15"]


def test_protocol_is_the_canonical_one_of_base(cfgs):
    base = load_yaml_strict(tg.DEFAULT_BASE)
    raw = yaml.safe_load((TDIR / FILE_A).read_text(encoding="utf-8"))
    for block in ("device", "preprocessing", "windows", "training"):
        assert raw[block] == base[block], block
    assert raw["split"] == base["split"]


def test_models_are_selected_plus_derived_in_v1_order(selected, cfgs):
    raw = yaml.safe_load((TDIR / FILE_A).read_text(encoding="utf-8"))
    want = {**{f: e["params"] for f, e in selected.selected.items()},
            **{n: d["params"] for n, d in selected.derived.items()}}
    assert raw["models"] == want
    assert raw["run_models"] == ["pca", "pca_pointwise", "conv_autoencoder", "conv_autoencoder_untrained",
                                 "lstm_autoencoder", "lstm_autoencoder_untrained", "lstm_forecaster",
                                 "rolling_zscore", "input_norm"]
    # appaiamento di D-69 (validatore): ogni *_untrained con il suo AE e gli stessi params
    for name, d in selected.derived.items():
        assert schema.MODEL_SCHEMAS[name].untrained_of == d["from"]
        p = dict(d["params"])
        assert p.pop(schema.SCORE_BATCH_KEY) == cfgs[FILE_A].training.batch_size
        assert p == selected.selected[d["from"]]["params"]
        assert selected.scoring(name) == selected.scoring(d["from"])


def test_selected_choices_match_the_committed_selection(selected):
    # fatti della nota «Fatto» del 2026-11-30 su D-41 (tabella delle configurazioni selezionate)
    assert {f: selected.slot(f) for f in selected.selected} == {
        "pca": 6, "pca_pointwise": 7, "conv_autoencoder": 2, "lstm_autoencoder": 8, "lstm_forecaster": 5,
        "rolling_zscore": 6, "input_norm": 1}
    assert selected.scoring("lstm_forecaster") == ("last", "top5", "robust")
    assert selected.scoring("rolling_zscore") == ("none", "native", "none")


def test_only_dev_machines(cfgs):
    dev = tg.load_dev_machines()
    assert all(tuple(c.data.machines) == tuple(dev) for c in cfgs.values())


# ------------------------------------------------------------------ fit_key
def test_canonical_split_reuses_the_selected_slot_fits(selected, cfgs):
    keys = _tasks(cfgs[FILE_A])
    for fam in selected.selected:
        slot = _tasks(load_experiment(TDIR / tg.SLOT_FILE.format(selected.slot(fam))))
        mine = {k: v for k, v in keys.items() if k[1] == fam}
        assert mine and mine == {k: v for k, v in slot.items() if k[1] == fam}, fam


def test_new_fits_are_exactly_the_untrained_aes_in_60_and_all_in_70(selected, cfgs):
    a, b = _tasks(cfgs[FILE_A]), _tasks(cfgs[FILE_B])
    old = set()
    for s in range(1, 9):
        old |= set(_tasks(load_experiment(TDIR / tg.SLOT_FILE.format(s))).values())
    old |= set(_tasks(load_experiment(V1)).values())
    new_a = {k for k, v in a.items() if v not in old}
    assert {k[1] for k in new_a} == set(selected.derived)
    assert len(a) == len(b) == 114 and len(new_a) == 36           # 78 riusati + 36 nuovi; 114 nuovi nel 70/15/15
    assert not set(b.values()) & (old | set(a.values()))
    assert set(a) == set(b)                                        # stessi (macchina, modello, seed)


# ------------------------------------------------------------------ prove di difetto su selected.yaml
def test_valid_selected_passes(grid, plan):
    s = _validate(_raw(), grid, plan)
    assert list(s.selected) == list(sel.families(grid))


@pytest.mark.parametrize("mutate, match", [
    (lambda r: r["provenance"].update(grid_sha256="0" * 64), "grid_sha256"),
    (lambda r: r["selected"].pop("pca_pointwise"), "chiavi attese"),
    (lambda r: r.update(extra=1), "chiavi attese"),
    (lambda r: r["selected"]["pca"]["params"].update(n_components=0.98), "diversi dal punto"),
    (lambda r: r["selected"]["pca"].update(slot=9), "slot"),
    (lambda r: r["selected"]["input_norm"].update(slot=2), "slot"),
    (lambda r: r["selected"]["lstm_forecaster"]["scoring"].update(window_time_agg="mean"), "non prodotto"),
    (lambda r: r["selected"]["rolling_zscore"]["scoring"].update(sensor_agg="max"), "non prodotto"),
    (lambda r: r["criterion"].update(ts_agg="mean"), "criterion"),
    (lambda r: r["derived"]["lstm_autoencoder_untrained"]["params"].update(score_batch_size=32), "derived"),
    (lambda r: r["derived"]["conv_autoencoder_untrained"]["scoring"].update(normalizer="std"), "derived"),
    (lambda r: r["derived"].pop("conv_autoencoder_untrained"), "derived"),
])
def test_defect_selected_yaml_is_rejected(grid, plan, mutate, match):
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        _validate(raw, grid, plan)


def test_defect_batch_size_of_base_changes_the_expected_derived(grid, plan):
    with pytest.raises(ConfigError, match="derived"):
        _validate(_raw(), grid, plan, batch=32)


def test_defect_non_canonical_base_split_is_rejected(selected, grid):
    base = load_yaml_strict(tg.DEFAULT_BASE)
    base["split"] = {"mode": "split3", "fractions": [0.5, 0.25, 0.25]}
    with pytest.raises(ConfigError, match="canonico"):
        sv.split_experiment(selected, grid, base, tg.load_dev_machines(), "x", sv.VARIANT_FRACTIONS)


def test_text_sha256_ignores_crlf(tmp_path):
    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(b"a: 1\nb: 2\n")
    crlf.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert sv.text_sha256(lf) == sv.text_sha256(crlf)


# ------------------------------------------------------------------ script
def _script(name, *args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True,
                          encoding="utf-8", env=env)


def test_script_check_mode(tmp_path):
    assert _script("make_split_experiments.py", "--check").returncode == 0
    r = _script("make_split_experiments.py", "--check", "--out", tmp_path)
    assert r.returncode == 1 and "diverso o mancante" in r.stdout
    assert _script("make_split_experiments.py", "--out", tmp_path).returncode == 0
    assert _script("make_split_experiments.py", "--check", "--out", tmp_path).returncode == 0
    (tmp_path / FILE_B).write_text((tmp_path / FILE_B).read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _script("make_split_experiments.py", "--check", "--out", tmp_path).returncode == 1
    bad = tmp_path / "bad.yaml"
    raw = _raw()
    raw["selected"].pop("pca")
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert _script("make_split_experiments.py", "--check", "--selected", bad).returncode == 2


def test_tuning_generator_ignores_the_split_files():
    assert _script("make_tuning_experiments.py", "--check").returncode == 0
