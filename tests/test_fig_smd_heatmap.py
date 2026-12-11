"""
Mappa di calore dei sensori di SMD (``scripts/fig_smd_heatmap.py``, capitolo 3).

Dati sintetici in ``tmp_path`` (D-16): spec e file dev/eval finti. Si verificano i sensori costanti (sull'intera
serie e sul solo train), la figura (immagine rasterizzata, scala 0–1, nessuna etichetta mostrata), il rifiuto di una
macchina che non sia di sviluppo prima di aprire qualunque file di label, l'assenza di letture in
``interpretation_label/`` e dei file di altre macchine, le uscite e il rifiuto di una cartella esistente.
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
T_TRAIN, T_TEST, N_FEAT = 60, 61, 7
CONST_COLS = (0, 2)      # costanti su train + test
HALF_CONST = 3           # costante sul train, variabile nel test


def _script():
    spec = importlib.util.spec_from_file_location("fig_smd_heatmap", ROOT / "scripts" / "fig_smd_heatmap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constant_sensors():
    mod = _script()
    x = np.random.default_rng(0).random((20, 5))
    x[:, 1] = 0.3
    x[:, 4] = 0.0
    assert mod.constant_sensors(x) == [1, 4]
    assert mod.constant_sensors(x[:, [0, 2, 3]]) == []


def test_figure_is_values_only():
    mod = _script()
    series = np.random.default_rng(1).random((50, 6)).astype(np.float32)
    fig = mod.make_figure(series, 20)
    ax = fig.axes[0]
    (im,) = ax.get_images()
    assert im.get_gid() == mod.IMAGE_GID and im.get_rasterized()
    assert im.get_clim() == (0.0, 1.0)
    assert im.get_array().shape == (6, 50)                    # righe = sensori, colonne = istanti
    assert np.array_equal(np.asarray(im.get_array()), series.T)
    assert ax.get_ylim()[0] > ax.get_ylim()[1]               # sensore 1 in alto
    assert [ln.get_xdata()[0] for ln in ax.get_lines()] == [19.5]   # solo il confine train/test
    assert not ax.patches and not fig.legends                  # nessuna etichetta mostrata
    assert ax.get_xlabel() == "indice dell'istante" and ax.get_ylabel() == "sensore"
    cb_ax = fig.axes[1]
    fig.canvas.draw()
    assert [t.get_text() for t in cb_ax.get_yticklabels()] == ["0", "0,25", "0,5", "0,75", "1"]


# ---------------------------------------------------------------- dataset sintetico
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
        y = np.zeros(T_TEST, dtype=int)
        y[10:15] = 1
        np.savetxt(data / "test_label" / f"{m}.txt", y, fmt="%d")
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
    opened.clear()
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
    opened.clear()
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out, "m-dev")) == 0

    assert any(p.endswith("test_label/m-dev.txt") for p in opened)
    assert not [p for p in opened if "interpretation_label" in p]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]

    assert {p.name for p in out.iterdir()} == {"smd_mappa.pdf", "smd_mappa.png", "info.json"}
    pdf = (out / "smd_mappa.pdf").read_bytes()
    assert pdf[:5] == b"%PDF-"
    assert b"/Producer" not in pdf and b"/Creator" not in pdf and b"/CreationDate" not in pdf
    assert (out / "smd_mappa.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["machine"] == "m-dev" and info["role"] == "dev"
    assert info["n_train"] == T_TRAIN and info["n_test"] == T_TEST and info["n_sensors"] == N_FEAT
    assert info["constant_sensors_whole_series_0based"] == [0, 2]
    assert info["constant_sensors_whole_series_1based"] == [1, 3]
    assert info["n_constant_sensors_whole_series"] == 2
    assert info["constant_sensors_train_0based"] == [0, 2, 3]
    assert info["constant_sensors_train_1based"] == [1, 3, 4]
    assert info["n_constant_sensors_train"] == 3
    assert info["constant_on_train_only_1based"] == [4]
    assert info["labels_shown"] is False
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
