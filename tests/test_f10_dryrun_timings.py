"""F10 passo 8f: ``scripts/f10_dryrun_timings.py`` legge solo tempi, chiavi e stati, mai valori.

Store finto in ``tmp_path`` con valori sentinella nelle colonne di valore, nelle loss dei fit, negli avvisi e nel
report: lo script non li carica (``usecols`` solo di chiave, controllato su ogni chiamata a ``pd.read_csv``) e non li
stampa. Prova di difetto: se lo script chiede una colonna di valore, il controllo del test fallisce."""

import csv
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.pipeline import table_schema as ts
from tests.test_table_schema import _free, _thr

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "f10_dryrun_timings.py"
VALUE_SENTINEL = 0.2718281828
LOSS_SENTINEL = 0.3141592653
SENTINELS = ("0.271828", "0.314159", "0.987654", "SENTINEL")


def _load_script():
    spec = importlib.util.spec_from_file_location("f10_dryrun_timings", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PLAN = {"scenarios": ["primary"], "window_time_aggs": ["last"], "scorings": [{"sensor_agg": "mean", "normalizer": "std"}],
        "ts_aggs": ["last"], "thresholds": {"static_pct": [98.0], "roll_quantile": [{"level": 99.5, "n_past": 1440}],
                                            "roll_robust_z": [], "oracle": True},
        "pa": ["static_pct"]}


def _registry(store: Path):
    cols = ["timestamp_utc", "run_id", "experiment", "kind", "stage", "commit", "dirty", "config_sha256", "plan_sha256",
            "status", "note"]
    rows = []
    for i, (stage, t0, t1) in enumerate((("fit", "10:00:00", "10:01:40"), ("analyze", "10:02:00", "10:07:00"),
                                         ("stats", "10:08:00", "10:08:30"))):
        rid = f"run{i}"
        for st, t in (("started", t0), ("completed", t1)):
            rows.append({"timestamp_utc": f"2026-12-12T{t}.000000Z", "run_id": rid, "experiment": "f10_dryrun",
                         "kind": "exploratory", "stage": stage, "commit": "abcdef0123", "dirty": "false",
                         "config_sha256": "c", "plan_sha256": "p", "status": st, "note": ""})
    with open(store / "registry.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _fit(store: Path):
    d = store / "fits" / "k1"
    d.mkdir(parents=True)
    meta = {"status": "complete", "machine": "machine-1-7", "created_by": {"experiment": "f10_dryrun"},
            "model": {"name": "conv_autoencoder"}, "fit_payload": {"seed": 42},
            "fit_info": {"fit_seconds": 50.0, "stopped_epoch": 10, "train_loss": [LOSS_SENTINEL],
                         "val_loss": [LOSS_SENTINEL]}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _tables(store: Path, thr_filter=None):
    t = store / "runs" / "exploratory" / "f10_dryrun" / "analyses" / "aid1" / "tables"
    t.mkdir(parents=True)
    free = _free()
    free["value"] = VALUE_SENTINEL
    thr = _thr()
    thr["value"] = VALUE_SENTINEL
    if thr_filter is not None:
        thr = thr[thr_filter(thr)]
    (t / "free.csv.gz").write_bytes(ts.to_csv_gz_bytes(free, "free"))
    (t / "thr.csv.gz").write_bytes(ts.to_csv_gz_bytes(thr, "thr"))


def _stats_and_report(store: Path, report: Path):
    s = store / "stats" / "sid1"
    s.mkdir(parents=True)
    doc = {"stats_id": "sid1", "rq": {"rq1a": {"status": "computed", "value": 0.9876543}, "rq2": {"status": "skipped"}},
           "warnings": ["SENTINEL avviso 0.987654321"]}
    (s / "stats.json").write_text(json.dumps(doc), encoding="utf-8")
    report.mkdir(parents=True)
    (report / "report.md").write_text("SENTINEL 0.2718281828", encoding="utf-8")


@pytest.fixture
def env(tmp_path):
    store, report = tmp_path / "store_dryrun", tmp_path / "report"
    store.mkdir()
    _registry(store)
    _fit(store)
    _tables(store)
    _stats_and_report(store, report)
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(PLAN), encoding="utf-8")
    return {"store": store, "report": report, "plan": plan, "tmp": tmp_path}


@pytest.fixture
def recorded(monkeypatch):
    """Ogni chiamata a pd.read_csv dello script, con i suoi usecols."""
    mod = _load_script()
    calls = []
    real = pd.read_csv

    def spy(*args, **kwargs):
        calls.append(kwargs.get("usecols"))
        return real(*args, **kwargs)
    monkeypatch.setattr(mod.pd, "read_csv", spy)
    return mod, calls


# colonne ammesse, fissate qui e non lette dallo script: identità e livelli, nessuna misura né colonna dalle label
ALLOWED = {"machine", "model", "seed", "scenario", "window_time_agg", "sensor_agg", "normalizer", "ts_agg", "metric",
           "threshold_policy", "threshold_level", "n_past", "pa"}


def check_only_key_columns(calls):
    """Il controllo del test: ogni lettura ha usecols esplicito, solo colonne ammesse."""
    assert calls, "nessuna tabella letta"
    for usecols in calls:
        assert usecols is not None, "lettura senza usecols: caricherebbe anche le colonne di valore"
        assert set(usecols) <= ALLOWED, sorted(set(usecols) - ALLOWED)
    assert {"value", "prevalence", "n_events"} <= set(ts.columns("free")) - ALLOWED


def _run(mod, env, capsys):
    rc = mod.main(["--store", str(env["store"]), "--plan", str(env["plan"]), "--report-dir", str(env["report"])])
    return rc, capsys.readouterr().out


def test_prints_times_states_and_no_values(env, recorded, capsys):
    mod, calls = recorded
    rc, out = _run(mod, env, capsys)
    assert rc == 0
    for s in SENTINELS:
        assert s not in out, s
    assert "f10_dryrun fit completed 100.0 s" in out
    assert "f10_dryrun analyze completed 300.0 s" in out and "f10_dryrun stats completed 30.0 s" in out
    assert "conv_autoencoder: fit 1, somma 50.0 s, mediana s/epoca 5.00" in out
    assert out.count("livelli mancanti: nessuno") == 2
    assert "rq1a=computed, rq2=skipped" in out and "report.md:" in out
    check_only_key_columns(calls)


def test_missing_level_is_reported(tmp_path, recorded, capsys):
    mod, _ = recorded
    store = tmp_path / "store_dryrun"
    store.mkdir()
    _tables(store, thr_filter=lambda d: d["threshold_policy"] != "roll_quantile")
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(PLAN), encoding="utf-8")
    mod.main(["--store", str(store), "--plan", str(plan), "--report-dir", str(tmp_path / "none")])
    out = capsys.readouterr().out
    assert '"threshold": ["roll_quantile|99.5|1440"]' in out


@pytest.mark.parametrize("name", ["store", "store_official"])
def test_refuses_other_stores(tmp_path, name, capsys):
    mod = _load_script()
    (tmp_path / name).mkdir()
    assert mod.main(["--store", str(tmp_path / name)]) == 2


def test_defect_value_column_is_detected(env, recorded, capsys, monkeypatch):
    """Se lo script chiedesse una colonna di valore (guardia interna tolta), il controllo del test fallirebbe."""
    mod, calls = recorded
    monkeypatch.setitem(mod.KEY_COLUMNS, "free", mod.KEY_COLUMNS["free"] + ("value",))
    monkeypatch.setattr(mod, "ALLOWED_COLUMNS", frozenset(mod.ALLOWED_COLUMNS | {"value"}))
    _run(mod, env, capsys)
    with pytest.raises(AssertionError):
        check_only_key_columns(calls)


def test_defect_internal_guard_refuses_value_column(env, monkeypatch):
    mod = _load_script()
    monkeypatch.setitem(mod.KEY_COLUMNS, "thr", mod.KEY_COLUMNS["thr"] + ("value",))
    with pytest.raises(RuntimeError, match="non di chiave"):
        mod.read_keys(env["store"] / "runs" / "exploratory" / "f10_dryrun" / "analyses" / "aid1" / "tables" / "thr.csv.gz",
                      "thr")
