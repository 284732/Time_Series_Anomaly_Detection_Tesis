"""
Conteggio dei sensori la cui uscita dello scaler canonico dipende dagli estremi del test (D-26;
``scripts/d26_dependent_sensors.py``).

Dati sintetici in ``tmp_path`` (D-16). Si verificano: le categorie per sensore con le ampiezze su fit, es, cal e test
(incluso un sensore costante su fit, es e test ma variabile in cal, contato tra i dipendenti), i totali con τ = 0,02
e con τ = 0, i confini presi da ``segment_bounds``, la lettura delle sole macchine di sviluppo, nessuna apertura dei
file di label né di ``interpretation_label/``, e il rifiuto di una cartella di uscita esistente.
"""

import builtins
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
T_TRAIN = T_TEST = 1000          # split3 60/20/20: fit [0, 600), es [600, 800), cal [800, 1000)
FIT, ES, CAL = slice(0, 600), slice(600, 800), slice(800, 1000)

# colonne del dato sintetico
WIDE, SMALL, SMALL_EDGE, ZERO_TEST, ZERO_ES, ZERO_CAL, CONST, WIDE2 = range(8)
N_FEAT = 8


def _script():
    spec = importlib.util.spec_from_file_location("d26_dependent_sensors",
                                                  ROOT / "scripts" / "d26_dependent_sensors.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _series(seed: int = 0):
    rng = np.random.default_rng(seed)
    tr = rng.uniform(0, 1, (T_TRAIN, N_FEAT))
    te = rng.uniform(0, 1, (T_TEST, N_FEAT))
    tr[FIT, SMALL] = rng.uniform(0.50, 0.51, 600)          # ampiezza su fit ≈ 0,01 ∈ (0; τ)
    tr[FIT, SMALL_EDGE] = 0.3
    tr[100, SMALL_EDGE] = 0.3 + 0.0199                     # appena sotto τ
    tr[FIT, WIDE2] = rng.uniform(0.40, 0.4205, 600)        # ampiezza ≈ 0,0205 ≥ τ
    tr[0, WIDE2], tr[1, WIDE2] = 0.40, 0.4205
    for c in (ZERO_TEST, ZERO_ES, ZERO_CAL, CONST):
        tr[:, c] = 0.2
        te[:, c] = 0.2
    te[:, ZERO_TEST] = rng.uniform(0, 1, T_TEST)           # nulla su fit, varia nel test
    tr[ES, ZERO_ES] = rng.uniform(0, 1, 200)               # nulla su fit, varia solo in es
    tr[CAL, ZERO_CAL] = rng.uniform(0, 1, 200)             # costante su fit, es e test, varia solo in cal
    return tr.astype(np.float32), te.astype(np.float32)


def _segs():
    from src.data.segments import segment_bounds
    from src.utils.schema import SplitConfig
    return segment_bounds(T_TRAIN, T_TEST, SplitConfig("split3", None, (0.6, 0.2, 0.2)), 100)


# ---------------------------------------------------------------- funzione pura
def test_bounds_are_the_canonical_split3():
    s = _segs()
    assert (s.fit.start, s.fit.stop, s.es.stop, s.cal.stop) == (0, 600, 800, 1000)


def test_classification_per_sensor():
    mod = _script()
    tr, te = _series()
    df = mod.classify_sensors(tr, te, _segs(), tau=0.02)
    assert df["sensor"].tolist() == list(range(N_FEAT))
    small = set(df.loc[df.small_fit, "sensor"])
    zero_var = set(df.loc[df.zero_fit_varying, "sensor"])
    const = set(df.loc[df.constant_all, "sensor"])
    assert small == {SMALL, SMALL_EDGE}
    assert zero_var == {ZERO_TEST, ZERO_ES, ZERO_CAL}
    assert const == {CONST}
    assert set(df.loc[df.dependent, "sensor"]) == small | zero_var
    # il sensore variabile solo in cal: costante su fit, es e test, eppure dipendente
    r = df.set_index("sensor").loc[ZERO_CAL]
    assert r.range_fit == 0 and r.range_es == 0 and r.range_test == 0 and r.range_cal > 0
    assert bool(r.dependent) and not bool(r.constant_all)


def test_tau0_keeps_only_zero_fit_varying():
    mod = _script()
    tr, te = _series()
    df = mod.classify_sensors(tr, te, _segs(), tau=0.0)
    assert not df.small_fit.any()
    assert set(df.loc[df.dependent, "sensor"]) == {ZERO_TEST, ZERO_ES, ZERO_CAL}


def test_threshold_uses_float32_tau_like_the_scaler():
    """Una colonna con ampiezza su fit esattamente float32(τ) non è sotto il pavimento; una appena sotto sì."""
    mod = _script()
    from src.preprocessing.scaler import SMDScaler
    tau32 = np.float32(0.02)
    tr, te = _series()
    tr[FIT, SMALL_EDGE] = 0.0
    tr[5, SMALL_EDGE] = tau32                                 # ampiezza = float32(τ)
    df = mod.classify_sensors(tr, te, _segs(), tau=0.02).set_index("sensor")
    sc = SMDScaler("minmax", None, 0.02).fit(tr[FIT])
    floor_active = (sc.fit_max_ - sc.fit_min_) < tau32
    assert df.small_fit.tolist() == [bool(v) and w > 0 for v, w in zip(floor_active, sc.fit_max_ - sc.fit_min_)]
    assert not df.loc[SMALL_EDGE, "small_fit"]


def test_summary_totals():
    mod = _script()
    tr, te = _series()
    df = pd.concat([mod.classify_sensors(tr, te, _segs(), tau=t).assign(machine="m", tau=t) for t in (0.02, 0.0)])
    pm = mod.per_machine(df)
    r = pm.set_index("tau").loc[0.02]
    assert (r.n_small_fit, r.n_zero_fit_varying, r.n_constant_all, r.n_dependent, r.n_sensors) == (2, 3, 1, 5, 8)
    r0 = pm.set_index("tau").loc[0.0]
    assert (r0.n_small_fit, r0.n_zero_fit_varying, r0.n_dependent) == (0, 3, 3)


# ---------------------------------------------------------------- script completo
def _make(tmp_path):
    data = tmp_path / "data"
    for sub in ("train", "test", "test_label", "interpretation_label"):
        (data / sub).mkdir(parents=True)
    for i, m in enumerate(("m-dev", "m-eval")):
        tr, te = _series(seed=i)
        np.savetxt(data / "train" / f"{m}.txt", tr, delimiter=",", fmt="%.6f")
        np.savetxt(data / "test" / f"{m}.txt", te, delimiter=",", fmt="%.6f")
        np.savetxt(data / "test_label" / f"{m}.txt", np.zeros(T_TEST, dtype=int), fmt="%d")
        (data / "interpretation_label" / f"{m}.txt").write_text("1-2:1\n", encoding="utf-8")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "split.yaml").write_text(yaml.safe_dump({"dev": ["m-dev"], "eval": ["m-eval"]}), encoding="utf-8")
    spec = {"name": "synth", "layout": "smd_txt", "n_features": N_FEAT, "max_len_diff": 1,
            "value_range": [0.0, 1.0], "label_values": [0, 1], "split_file": "split.yaml", "hashes_file": None,
            "groups": {"1": ["m-dev", "m-eval"]}}
    (cfg / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return cfg / "spec.yaml", data


@pytest.fixture
def opened(monkeypatch):
    seen = []
    real_open, real_io_open = builtins.open, io.open

    def rec(fn):
        def wrapped(path, *a, **k):
            if isinstance(path, (str, bytes, os.PathLike)):
                seen.append(Path(os.fsdecode(path)).as_posix())
            return fn(path, *a, **k)
        return wrapped

    monkeypatch.setattr(builtins, "open", rec(real_open))
    monkeypatch.setattr(io, "open", rec(real_io_open))
    return seen


def test_main_reads_only_dev_train_test(tmp_path, opened):
    mod = _script()
    spec, data = _make(tmp_path)
    opened.clear()
    out = tmp_path / "out"
    assert mod.main(["--spec", str(spec), "--data-dir", str(data), "--out", str(out)]) == 0
    assert any(p.endswith("train/m-dev.txt") for p in opened)          # controllo positivo
    assert any(p.endswith("test/m-dev.txt") for p in opened)
    assert not [p for p in opened if "test_label" in p or "interpretation_label" in p]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]

    assert {p.name for p in out.iterdir()} == {"per_sensor.csv", "per_machine.csv", "summary.json", "report.md"}
    sm = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert sm["machines"] == ["m-dev"]
    assert sm["bounds"]["m-dev"] == {"fit": [0, 600], "es": [600, 800], "cal": [800, 1000], "test": [0, 1000]}
    t = sm["totals"]["0.02"]
    assert (t["n_small_fit"], t["n_zero_fit_varying"], t["n_constant_all"], t["n_dependent"]) == (2, 3, 1, 5)
    assert sm["totals"]["0.0"]["n_dependent"] == 3
    assert sm["labels_read"] is False


def test_main_refuses_existing_output(tmp_path):
    mod = _script()
    spec, data = _make(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    assert mod.main(["--spec", str(spec), "--data-dir", str(data), "--out", str(out)]) == 2
    assert list(out.iterdir()) == []
