"""
Estratto dei file di SMD (``scripts/fig_smd_files_excerpt.py``, capitolo 3).

Dati sintetici in ``tmp_path`` (D-16): spec e file dev/eval finti. Si verificano i campi copiati come testo (nessuna
riconversione dei float), la finestra di righe attorno alla prima label 1, il rifiuto di una macchina che non sia di
sviluppo prima di aprire qualunque file di label, l'assenza di letture in ``interpretation_label/`` e dei file di
altre macchine, le uscite e il rifiuto di una cartella esistente.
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
T_TRAIN, T_TEST, N_FEAT = 40, 41, 7
K_FIRST = 12                 # riga (base 1) della prima label 1


def _script():
    spec = importlib.util.spec_from_file_location("fig_smd_files_excerpt",
                                                  ROOT / "scripts" / "fig_smd_files_excerpt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- funzioni pure
def test_separator_and_lines():
    mod = _script()
    assert mod.detect_separator("0.1,0.2") == ","
    assert mod.detect_separator("0.1\t0.2") == "\t"
    with pytest.raises(ValueError):
        mod.detect_separator("0.1")
    assert mod.text_lines(b"a,b\r\nc,d\n") == ["a,b", "c,d"]


def test_first_one_and_window():
    mod = _script()
    assert mod.first_one(["0", "0", "1", "1"]) == 3
    with pytest.raises(ValueError):
        mod.first_one(["0", "0"])
    assert mod.label_window(100, 10) == (8, 12)
    assert mod.label_window(100, 1) == (1, 3)           # ritagliata all'inizio
    assert mod.label_window(100, 100) == (98, 100)      # ritagliata alla fine


def test_render_tex_uses_only_booktabs_and_texttt():
    mod = _script()
    tex = mod.render_tex([(1, ["0.100000", "1e-05"])], [(1234, "1")], "x")
    assert r"\texttt{0.100000}" in tex and r"\texttt{1e-05}" in tex
    assert r"riga & 1 & 2 & \dots \\" in tex
    assert r"1.234 & \texttt{1} \\" in tex
    assert tex.count(r"\begin{tabular}") == 2 and tex.count(r"\toprule") == 2
    assert r"\usepackage" not in tex.replace(r"% richiede \usepackage{booktabs}", "")


# ---------------------------------------------------------------- dataset sintetico
def _labels():
    y = np.zeros(T_TEST, dtype=int)
    y[K_FIRST - 1:K_FIRST + 3] = 1
    y[30:33] = 1
    return y


def _make(tmp_path):
    data = tmp_path / "data"
    for sub in ("train", "test", "test_label", "interpretation_label"):
        (data / sub).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for m in ("m-dev", "m-eval"):
        tr = rng.random((T_TRAIN, N_FEAT))
        tr[0, 0] = 0.5                                   # scritto "0.500000e+00": va copiato come testo
        lines = [",".join(f"{v:.6e}" for v in row) for row in tr]
        (data / "train" / f"{m}.txt").write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
        np.savetxt(data / "test" / f"{m}.txt", rng.random((T_TEST, N_FEAT)), delimiter=",", fmt="%.6f")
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
    assert {p.name for p in out.iterdir()} == {"smd_estratto.tex", "info.json"}

    raw = (data / "train" / "m-dev.txt").read_text(encoding="ascii").splitlines()
    expected_fields = [ln.split(",")[:5] for ln in raw[:4]]
    tex = (out / "smd_estratto.tex").read_text(encoding="utf-8")
    for fields in expected_fields:                      # testo identico al file, non riconvertito
        assert " & ".join(rf"\texttt{{{f}}}" for f in fields) in tex
    assert r"\texttt{5.000000e-01}" in tex

    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["machine"] == "m-dev" and info["role"] == "dev"
    assert info["separator"] == ","
    assert info["n_fields_per_line"] == N_FEAT == info["n_features_expected"]
    assert info["n_train_lines"] == T_TRAIN and info["n_label_lines"] == T_TEST
    assert info["train_rows_shown"] == [1, 2, 3, 4]
    assert info["train_fields_shown"] == {str(i + 1): f for i, f in enumerate(expected_fields)}
    assert info["k_first_label_1"] == K_FIRST
    assert info["label_rows_shown"] == [K_FIRST - 2, K_FIRST + 2]
    y = _labels()
    assert info["label_values_shown"] == {str(r): str(y[r - 1]) for r in range(K_FIRST - 2, K_FIRST + 3)}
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
