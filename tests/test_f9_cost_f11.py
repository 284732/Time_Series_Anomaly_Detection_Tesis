"""
F9 passo 8: costo, disco e calendario di F11 (``src/planning/cost.py``, ``scripts/f9_cost_f11.py``; piano approvato
il 2026-12-01).

Dati sintetici e ``meta.json`` finti (D-16): lunghezze dal solo conteggio di righe (la cartella delle label non
esiste), unità di fit riconosciute, tassi come mediane (adattamento dichiarato della regola del 2026-11-30), scenari
(pilota, principale, × 1,25 separata, tetto), coefficienti di analyze del passo 6 (k = 8 → 1,49 h con i numeri veri),
disco, calendario, back-test, durate dal registro e rifiuti dello script.
"""

import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.planning import cost as co
from src.utils.config import load_experiment
from tests.fixtures.git_repo import make_repo

ROOT = Path(__file__).resolve().parents[1]
W, STEP = 100, 5


def _script():
    spec = importlib.util.spec_from_file_location("f9_cost_f11", ROOT / "scripts" / "f9_cost_f11.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def split():
    return load_experiment(ROOT / "configs" / "experiments" / "tuning" / "split_60_20_20.yaml").split


def _meta(name, det, n_train=10_000, n_test=10_000, unit="windows", stopped=None, fit_s=10.0, res_s=2.0,
          status="complete", machine="m1", seed=42):
    fit_len = int(0.6 * n_train)
    n = fit_len if unit == "points" else (fit_len - W) // STEP + 1
    return {"status": status, "machine": machine, "seed": None if det else seed,
            "model": {"name": name, "deterministic": det},
            "fit_info": {"n_fit_samples": n, "stopped_epoch": stopped},
            "segments": {"fit": [0, fit_len], "n_train": n_train, "n_test": n_test},
            "timings": {"fit_seconds": fit_s, "residual_seconds": res_s}}


# ------------------------------------------------------------------ lunghezze
def test_machine_lengths_counts_lines_and_never_needs_labels(tmp_path, split):
    for sub, n in (("train", 1000), ("test", 1001)):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "m1.txt").write_text("0,0\n" * n, encoding="utf-8")
    assert not (tmp_path / "test_label").exists()
    df = co.machine_lengths(tmp_path, ["m1"], split, W, STEP)
    r = df.iloc[0]
    assert (r["n_train"], r["n_test"], r["test_len"]) == (1000, 1001, 1001)
    assert r["fit_windows"] == (r["fit_len"] - W) // STEP + 1 and r["fit_points"] == r["fit_len"]
    assert r["fit_len"] + r["cal_len"] < 1000                 # es tra fit e cal


# ------------------------------------------------------------------ meta.json e tassi
def test_fit_records_units_and_defects():
    metas = {"a": _meta("conv", False, stopped=50), "b": _meta("pcap", True, unit="points")}
    rec = co.fit_records(["a", "b"], metas.get, W, STEP)
    assert list(rec["unit"]) == ["windows", "points"] and list(rec["trained"]) == [True, False]
    assert list(rec["deterministic"]) == [False, True] and rec["n_points"].tolist() == [20_000, 20_000]
    bad = _meta("x", True)
    bad["fit_info"]["n_fit_samples"] = 7
    with pytest.raises(co.CostError, match="né punti né finestre"):
        co.fit_records(["c"], {"c": bad}.get, W, STEP)
    with pytest.raises(co.CostError, match="non completo"):
        co.fit_records(["d"], {"d": _meta("x", True, status="failed")}.get, W, STEP)
    with pytest.raises(co.CostError):
        co.fit_records(["z"], {}.get, W, STEP)


def test_rates_are_medians_per_unit():
    metas = {f"k{i}": _meta("conv", False, stopped=e, fit_s=f) for i, (e, f) in
             enumerate(((10, 100.0), (20, 400.0), (40, 400.0)))}
    rec = co.fit_records(list(metas), metas.get, W, STEP)
    rt = co.rates(rec).iloc[0]
    n = rec["n_units"].iloc[0]
    assert rt["fit_rate"] == pytest.approx(np.median([100 / (10 * n), 400 / (20 * n), 400 / (40 * n)]))
    assert rt["epochs"] == 20 and rt["residual_rate"] == pytest.approx(2.0 / 20_000)
    mixed = pd.concat([rec, rec.assign(unit="points")])
    with pytest.raises(co.CostError, match="misti"):
        co.rates(mixed)


# ------------------------------------------------------------------ stima dei fit
def _lengths(n=2):
    return pd.DataFrame([{"machine": f"e{i}", "n_train": 10_000, "n_test": 10_000, "fit_len": 6000, "cal_len": 2000,
                          "test_len": 10_000, "fit_windows": 1181, "fit_points": 6000} for i in range(n)])


def test_estimate_fits_scenarios():
    rt = pd.DataFrame([{"model": "conv", "trained": True, "deterministic": False, "unit": "windows",
                        "fit_rate": 0.001, "epochs": 50.0, "residual_rate": 1e-4},
                       {"model": "pcap", "trained": False, "deterministic": True, "unit": "points",
                        "fit_rate": 1e-5, "epochs": 0.0, "residual_rate": 2e-4}])
    est = co.estimate_fits(rt, _lengths(), {"conv": 0.0005}, max_epochs=100).set_index("model")
    resid = 1e-4 * 20_000 * 2 * 5
    assert est.loc["conv", "n_fits"] == 10 and est.loc["pcap", "n_fits"] == 2
    assert est.loc["conv", "seconds_main"] == pytest.approx(0.001 * 50 * 1181 * 2 * 5 + resid)
    assert est.loc["conv", "seconds_lower"] == pytest.approx(0.0005 * 50 * 1181 * 2 * 5 + resid)
    assert est.loc["conv", "seconds_cap"] == pytest.approx(0.001 * 100 * 1181 * 2 * 5 + resid)
    assert est.loc["conv", "seconds_main_x1.25"] == pytest.approx(1.25 * est.loc["conv", "seconds_main"])
    assert est.loc["conv", "seconds_cap_x1.25"] == pytest.approx(1.25 * est.loc["conv", "seconds_cap"])
    p = est.loc["pcap"]
    assert p["seconds_lower"] == p["seconds_main"] == p["seconds_cap"] == pytest.approx(
        1e-5 * 6000 * 2 + 2e-4 * 20_000 * 2)
    with pytest.raises(co.CostError, match="pilota"):
        co.estimate_fits(rt, _lengths(), {}, max_epochs=100)


# ------------------------------------------------------------------ analyze
def test_analyze_coefficients_reproduce_step_6():
    coef = co.analyze_coefficients(336.666341, 1039.146358, 19 * 194_426)
    assert coef["static"] == pytest.approx(9.114e-5, rel=1e-3)
    assert coef["per_pair"] == pytest.approx(2.377e-5, rel=1e-3)
    assert co.analyze_seconds(coef, 29 * 655_676, 8) / 3600 == pytest.approx(1.486, abs=1e-3)
    assert co.analyze_seconds(coef, 29 * 655_676, 0) / 3600 == pytest.approx(0.481, abs=1e-3)
    assert co.analysis_units(_lengths(), 29) == 29 * 2 * 12_000


# ------------------------------------------------------------------ disco
def test_disk(tmp_path):
    d = tmp_path / "fit"
    d.mkdir()
    (d / "residuals.npz").write_bytes(b"x" * 1000)
    (d / "residuals.json").write_bytes(b"x" * 10)
    (d / "checkpoint").write_bytes(b"x" * 300)
    (d / "meta.json").write_bytes(b"x" * 20)
    assert co.fit_dir_sizes(d) == {"residual_bytes": 1010, "fixed_bytes": 320}
    rec = pd.DataFrame([{"fit_key": "a", "model": "conv", "n_points": 101},
                        {"fit_key": "b", "model": "conv", "n_points": 202}])
    dr = co.disk_rates(rec, {"a": {"fixed_bytes": 300, "residual_bytes": 1010},
                             "b": {"fixed_bytes": 500, "residual_bytes": 2020}})
    assert dr.iloc[0]["fixed_bytes"] == 400 and dr.iloc[0]["residual_bytes_per_point"] == pytest.approx(10.0)
    rt = pd.DataFrame([{"model": "conv", "deterministic": False}])
    est = co.estimate_disk(dr, rt, _lengths())
    assert est.iloc[0]["bytes"] == pytest.approx((400 * 2 + 10 * 40_000) * 5)
    assert co.analysis_disk_bytes(100, 900, 4, 2.0) == pytest.approx((100 + 4 * 100) * 2.0)


# ------------------------------------------------------------------ calendario
def test_calendar_arithmetic():
    cal = co.calendar(10.0, {0: 1.0, 8: 2.0}, n_experiments=(1, 2), hours_per_day=(24, 12),
                      start_dates=("2026-12-03",), deadlines=("2026-12-10",), margin=0.10)
    r = cal[(cal["n_experiments"] == 2) & (cal["fit_margin"] == 0.10) & (cal["k_pairs"] == 8)
            & (cal["hours_per_day"] == 12)].iloc[0]
    assert r["hours"] == pytest.approx(2 * (11.0 + 2.0)) and r["days_needed"] == pytest.approx(26 / 12)
    end = dt.datetime(2026, 12, 3) + dt.timedelta(days=26 / 12)
    assert r["end"] == end.strftime("%Y-%m-%d %H:%M")
    assert r["margin_days_2026-12-10"] == pytest.approx((dt.datetime(2026, 12, 11) - end).total_seconds() / 86400)
    assert len(cal) == 2 * 2 * 2 * 2
    full = co.calendar(1.0, {0: 0.0})
    assert set(full["start"]) == set(co.START_DATES) == {"2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"}
    assert set(full["fit_margin"]) == {0.0, 0.10} and set(full["hours_per_day"]) == {24, 16, 10}


# ------------------------------------------------------------------ back-test e registro
def test_backtest():
    rt = pd.DataFrame([{"model": "conv", "trained": True, "fit_rate": 0.01, "epochs": 10.0, "residual_rate": 0.0},
                       {"model": "pca", "trained": False, "fit_rate": 0.001, "epochs": 0.0, "residual_rate": 0.0}])
    actual = pd.DataFrame([{"model": "conv", "n_units": 100, "n_points": 1, "stopped_epoch": 20,
                            "fit_seconds": 25.0, "residual_seconds": 0.0},
                           {"model": "pca", "n_units": 1000, "n_points": 1, "stopped_epoch": 0,
                            "fit_seconds": 1.0, "residual_seconds": 0.0}])
    b = co.backtest(rt, actual, wall_seconds=30.0)
    assert b["estimate_epochs_60_20_20"] == pytest.approx(10 + 1) and b["estimate_actual_epochs"] == pytest.approx(21)
    assert b["actual_fit_seconds_sum"] == 26 and b["wall_over_estimate"] == pytest.approx(30 / 11)
    assert b["wall_over_sum"] == pytest.approx(30 / 26)


def test_registry_duration():
    rows = [{"run_id": "r", "status": "started", "timestamp_utc": "2026-11-30T11:17:59.081363Z"},
            {"run_id": "r", "status": "completed", "timestamp_utc": "2026-11-30T13:46:59.820571Z"}]
    assert co.registry_duration(rows, "r") == pytest.approx(8940.739208)
    with pytest.raises(co.CostError):
        co.registry_duration(rows[:1], "r")


# ------------------------------------------------------------------ script
def test_script_registry_helpers(tmp_path):
    s = _script()
    rows = [{"experiment": "e", "stage": "analyze", "status": "completed", "plan_sha256": "p" * 64,
             "note": "analysis_id abc123", "run_id": "r1"},
            {"experiment": "e", "stage": "analyze", "status": "started", "plan_sha256": "p" * 64, "note": "",
             "run_id": "r1"},
            {"experiment": "e", "stage": "fit", "status": "completed", "plan_sha256": "", "note": "", "run_id": "f1"}]
    assert s.completed_analysis(rows, "e", "p" * 64) == ("r1", "abc123")
    with pytest.raises(co.CostError):
        s.completed_analysis(rows, "e", "q" * 64)
    with pytest.raises(co.CostError):
        s.completed_analysis(rows + rows[:1], "e", "p" * 64)
    assert s.completed_fit_run(rows, "e") == "f1"


def test_script_pilot_keys(tmp_path):
    s = _script()

    class Sel:
        selected = {"conv_autoencoder": {"params": {"channels": [16, 32], "latent_dim": 8}}}

    for key, params in (("k1", {"channels": [16, 32], "latent_dim": 8}), ("k2", {"channels": [32, 64],
                                                                                 "latent_dim": 8})):
        d = tmp_path / "fits" / key
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"model": {"name": "conv_autoencoder"},
                                                 "fit_payload": {"model": {"params": params}}}), encoding="utf-8")
    assert s.pilot_keys(tmp_path, Sel()) == ["k1"]


def _fake_inp():
    def recs(name, det, stopped, n=2):
        metas = {f"{name}{i}": _meta(name, det, stopped=stopped, machine=f"m{i}") for i in range(n)}
        return metas
    sel = {**recs("conv_autoencoder", False, 50), **recs("pca", True, None)}
    pil = recs("conv_autoencoder", False, 3)
    rec_sel = co.fit_records(list(sel), sel.get, W, STEP)
    return {"rec_sel": rec_sel, "rec_pilot": co.fit_records(list(pil), pil.get, W, STEP),
            "rec_bt": rec_sel, "wall_bt": 500.0, "lengths_eval": _lengths(3), "lengths_dev": _lengths(2)
            .assign(machine=["d0", "d1"]), "max_epochs": 100,
            "sizes": {k: {"fixed_bytes": 100, "residual_bytes": 1000} for k in sel},
            "timing_seconds": {"without": 100.0, "with": 300.0}, "timing_bytes": {"without": 1e6, "with": 3e6},
            "fits_per_machine_v1": 19, "timing_machines": ["d0", "d1"], "provenance": {"analysis_x": "abc"}}


def test_script_compute_and_outputs(tmp_path, monkeypatch):
    s = _script()
    res = s.compute(_fake_inp())
    assert set(res["analyze_hours"]) == set(co.K_PAIRS)
    assert res["analyze_hours"][8] > res["analyze_hours"][0]
    assert set(res["fits"]["model"]) == {"conv_autoencoder", "pca"}
    monkeypatch.setattr(s, "collect", lambda args: _fake_inp())
    assert s.main(["--out", str(tmp_path / "out"), "--repo-root", str(make_repo(tmp_path / "repo"))]) == 0
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert names == {"lengths.csv", "rates.csv", "fits_estimate.csv", "analyze.csv", "disk.csv", "backtest.csv",
                     "calendar.csv", "report.md"}
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "correzione empirica" in text and "Calendario" in text


def test_script_refusals(tmp_path, monkeypatch):
    s = _script()
    repo = make_repo(tmp_path / "repo")
    (tmp_path / "exists").mkdir()
    assert s.main(["--out", str(tmp_path / "exists"), "--repo-root", str(repo)]) == 2
    called = []
    monkeypatch.setattr(s, "collect", lambda args: called.append(1))
    monkeypatch.setattr(s.sc, "non_dev_machines", lambda *a, **k: ["split_x.yaml: machine-1-2"])
    assert s.main(["--out", str(tmp_path / "o1"), "--repo-root", str(repo)]) == 2 and not called
    monkeypatch.undo()
    monkeypatch.setattr(s, "collect", lambda args: (_ for _ in ()).throw(co.CostError("incoerente")))
    assert s.main(["--out", str(tmp_path / "o2"), "--repo-root", str(repo)]) == 1
    (repo / "nuovo.txt").write_text("x", encoding="utf-8")
    assert s.main(["--out", str(tmp_path / "o3"), "--repo-root", str(repo)]) == 2
    assert not any((tmp_path / n).exists() for n in ("o1", "o2", "o3"))
