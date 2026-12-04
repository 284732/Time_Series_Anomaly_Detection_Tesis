"""
Figura illustrativa di SMD (``scripts/fig_smd_example.py``, capitolo 3).

Dati sintetici in ``tmp_path`` (D-16): spec e file dev/eval finti. Si verificano la regola dei sensori (salta i
costanti sull'intera serie, prende i primi 4 per indice di colonna), gli eventi come tratti massimali di 1, il rifiuto
di una macchina che non sia di sviluppo prima di aprire qualunque file di label, l'assenza di letture in
``interpretation_label/`` e di letture dei file di altre macchine, le uscite e il rifiuto di una cartella esistente.
"""

import builtins
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
W = 100          # deve coincidere con windows.window_size di configs/base.yaml (controllato sotto)
T_TRAIN, T_TEST, N_FEAT = 400, 401, 7
CONST_COLS = (0, 2)      # costanti su train + test
HALF_CONST = 3           # costante sul train, variabile nel test: non è costante sull'intera serie


def _script():
    spec = importlib.util.spec_from_file_location("fig_smd_example", ROOT / "scripts" / "fig_smd_example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- funzioni pure
def test_sensor_rule_skips_constants_and_takes_first_four():
    mod = _script()
    rng = np.random.default_rng(0)
    x = rng.random((50, 9)).astype(np.float32)
    x[:, 0] = 0.0
    x[:, 2] = 0.37
    x[:, 5] = 1.0
    assert mod.select_sensors(x) == [1, 3, 4, 6]
    assert mod.select_sensors(x, k=2) == [1, 3]


def test_sensor_rule_uses_the_whole_series():
    mod = _script()
    train = np.zeros((10, 5), dtype=np.float32)
    test = np.zeros((10, 5), dtype=np.float32)
    test[3, 0] = 0.5          # costante nel train, non nella serie intera: si prende
    for c in (2, 3, 4):
        train[:, c] = np.linspace(0, 1, 10)
    assert mod.select_sensors(np.vstack([train, test])) == [0, 2, 3, 4]


def test_sensor_rule_fails_with_too_few_non_constant():
    mod = _script()
    x = np.zeros((10, 5), dtype=np.float32)
    x[:, 1] = np.linspace(0, 1, 10)
    with pytest.raises(ValueError):
        mod.select_sensors(x)


def test_events_are_maximal_runs_of_ones():
    mod = _script()
    assert mod.label_events(np.array([0, 0, 1, 1, 1, 0, 1, 0])) == [(2, 5), (6, 7)]
    assert mod.label_events(np.array([1, 1, 0, 1])) == [(0, 2), (3, 4)]
    assert mod.label_events(np.array([0, 0, 0])) == []
    assert mod.label_events(np.array([1, 1, 1])) == [(0, 3)]
    assert mod.label_events(np.array([], dtype=int)) == []


def test_events_match_pipeline_definition():
    """Stessa definizione degli eventi usata dallo stadio di analisi per ``n_events``."""
    from src.evaluation.protocol import _segments
    mod = _script()
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = (rng.random(200) < 0.3).astype(int)
        assert mod.label_events(y) == [(int(s), int(e)) for s, e in _segments(y)]


def test_one_tick_per_event_at_event_start():
    mod = _script()
    n_train = 30
    series = np.random.default_rng(2).random((70, 5)).astype(np.float32)
    events = mod.label_events(np.array([0, 0, 1, 1, 1, 0, 1, 0] + [0] * 32))   # 2 eventi, uno di 1 istante
    fig = mod.make_figure(series, n_train, [0, 1, 2, 3], events)
    assert mod.n_event_ticks(fig) == len(events) == 2
    (ln,) = mod.event_tick_artists(fig)
    assert list(ln.get_xdata()) == [n_train + 2 - 0.5, n_train + 6 - 0.5]
    # la riga delle tacche sta sopra il primo pannello dei sensori
    tick_ax, first = ln.axes, fig.axes[1]
    assert tick_ax is fig.axes[0] and tick_ax.get_position().y0 >= first.get_position().y1
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["fine del train", "evento", "inizio di un evento"]
    # nessuna tacca senza eventi
    assert mod.n_event_ticks(mod.make_figure(series, n_train, [0, 1, 2, 3], [])) == 0


def test_window_size_constant_matches_base_config():
    mod = _script()
    assert mod.window_size_from_base() == W


# ---------------------------------------------------------------- dataset sintetico
def _labels():
    y = np.zeros(T_TEST, dtype=int)
    y[50:60] = 1             # interamente prima della regione valutata [99, T-99)
    y[95:110] = 1            # a cavallo dell'inizio della regione
    y[200:210] = 1
    y[215:216] = 1
    y[295:305] = 1           # a cavallo della fine (T - 99 = 302)
    y[395:401] = 1           # interamente dopo
    return y


def _make(tmp_path):
    data = tmp_path / "data"
    for sub in ("train", "test", "test_label", "interpretation_label"):
        (data / sub).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for m in ("m-dev", "m-eval"):
        tr = rng.random((T_TRAIN, N_FEAT))
        te = rng.random((T_TEST, N_FEAT))
        for c in CONST_COLS:
            tr[:, c] = 0.25
            te[:, c] = 0.25
        tr[:, HALF_CONST] = 0.0
        np.savetxt(data / "train" / f"{m}.txt", tr, delimiter=",", fmt="%.6f")
        np.savetxt(data / "test" / f"{m}.txt", te, delimiter=",", fmt="%.6f")
        np.savetxt(data / "test_label" / f"{m}.txt", _labels(), fmt="%d")
        (data / "interpretation_label" / f"{m}.txt").write_text("1-2:1,2\n", encoding="utf-8")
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
    """Registra ogni file aperto e ogni cartella elencata (open, io.open, os.scandir, os.listdir)."""
    seen = []
    real_open, real_io_open, real_scandir, real_listdir = builtins.open, io.open, os.scandir, os.listdir

    def rec(fn):
        def wrapped(path=".", *a, **k):
            if isinstance(path, (str, bytes, os.PathLike)):
                seen.append(Path(os.fsdecode(path)).as_posix())
            return fn(path, *a, **k)
        return wrapped

    monkeypatch.setattr(builtins, "open", rec(real_open))
    monkeypatch.setattr(io, "open", rec(real_io_open))
    monkeypatch.setattr(os, "scandir", rec(real_scandir))
    monkeypatch.setattr(os, "listdir", rec(real_listdir))
    return seen


def _args(spec, data, out, machine):
    return ["--spec", str(spec), "--data-dir", str(data), "--out", str(out), "--machine", machine]


def test_refuses_non_dev_machine_before_reading_labels(tmp_path, opened):
    mod = _script()
    spec, data = _make(tmp_path)
    opened.clear()                       # solo ciò che apre lo script, non la creazione dei dati
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out, "m-eval")) == 2
    assert not out.exists()
    assert not [p for p in opened if "test_label/" in p and p.endswith(".txt")]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]


def test_refuses_unknown_machine(tmp_path):
    mod = _script()
    spec, data = _make(tmp_path)
    assert mod.main(_args(spec, data, tmp_path / "out", "m-nessuna")) == 2
    assert not (tmp_path / "out").exists()


def test_dev_run_outputs_and_reads_only_its_own_files(tmp_path, opened):
    mod = _script()
    spec, data = _make(tmp_path)
    opened.clear()                       # solo ciò che apre lo script, non la creazione dei dati
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out, "m-dev")) == 0

    # controllo positivo: il registro funziona e vede la label della macchina dev
    assert any(p.endswith("test_label/m-dev.txt") for p in opened)
    assert not [p for p in opened if "interpretation_label" in p]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]

    assert {p.name for p in out.iterdir()} == {"smd_esempio.pdf", "smd_esempio.png", "info.json"}
    assert (out / "smd_esempio.pdf").read_bytes()[:5] == b"%PDF-"
    assert (out / "smd_esempio.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["machine"] == "m-dev" and info["role"] == "dev"
    assert info["sensors_0based"] == [1, 3, 4, 5]
    assert info["sensors_1based"] == [2, 4, 5, 6]
    assert info["constant_sensors_skipped_0based"] == [0, 2]
    assert info["n_train"] == T_TRAIN and info["n_test"] == T_TEST
    y = _labels()
    assert info["n_events_test"] == 6
    assert info["n_event_start_ticks"] == 6
    assert info["prevalence_test"] == pytest.approx(y.sum() / T_TEST)
    lo, hi = W - 1, T_TEST - (W - 1)
    assert info["eval_region"] == [lo, hi]
    assert info["n_eval_points"] == hi - lo
    assert info["n_events_eval_region"] == 4     # 95-110, 200-210, 215, 295-305 ritagliati
    assert info["prevalence_eval_region"] == pytest.approx(y[lo:hi].sum() / (hi - lo))
    assert info["data_version"].startswith("dv1-") and info["labels_version"].startswith("lv1-")
    assert "commit" in info["git"] and "dirty" in info["git"]


def test_refuses_existing_output_dir(tmp_path):
    mod = _script()
    spec, data = _make(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert mod.main(_args(spec, data, out, "m-dev")) == 2
    assert [p.name for p in out.iterdir()] == ["keep.txt"]
