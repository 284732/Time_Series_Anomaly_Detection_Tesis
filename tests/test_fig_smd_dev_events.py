"""
Eventi nel test delle macchine di sviluppo di SMD (``scripts/fig_smd_dev_events.py``, capitolo 3).

Dati sintetici in ``tmp_path`` (D-16): spec e file dev/eval finti; ``DEV_ORDER`` e i valori di riferimento di §7
sostituiti con quelli sintetici. Si verificano le statistiche della regione valutata (D-20, D-22), il controllo
bloccante con §7 (nessuna uscita se non coincide), il rifiuto di macchine diverse dalle dev prima di aprire
qualunque file di label, l'assenza di letture in ``interpretation_label/`` e dei file delle macchine di
valutazione, le uscite e il rifiuto di una cartella esistente.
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
N_FEAT = 5
LEN = {"m-a": (400, 401), "m-b": (350, 350), "m-eval": (400, 400)}


def _script():
    spec = importlib.util.spec_from_file_location("fig_smd_dev_events", ROOT / "scripts" / "fig_smd_dev_events.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _labels(m):
    y = np.zeros(LEN[m][1], dtype=int)
    if m == "m-a":
        y[50:60] = 1        # interamente prima della regione valutata [99, 302)
        y[95:110] = 1       # a cavallo dell'inizio
        y[200:201] = 1      # un solo istante
        y[295:305] = 1      # a cavallo della fine
        y[395:401] = 1      # interamente dopo
    elif m == "m-b":
        y[150:170] = 1
    else:
        y[100:300] = 1
    return y


# ---------------------------------------------------------------- funzioni pure
def test_window_size_matches_base_config():
    from scripts.fig_smd_example import window_size_from_base
    assert window_size_from_base() == W


def test_eval_stats_clip_to_primary_region():
    mod = _script()
    y = _labels("m-a")
    st = mod.eval_stats(y, W)
    lo, hi = W - 1, 401 - (W - 1)
    assert st["eval_region"] == [lo, hi] and st["n_eval_points"] == hi - lo
    assert st["n_events"] == 3                       # 95-110, 200, 295-305 ritagliati
    assert st["n_anomalous_points"] == int(y[lo:hi].sum()) == 11 + 1 + 7
    assert st["prevalence"] == pytest.approx(19 / (hi - lo))


def test_pct2_and_check_section7():
    mod = _script()
    assert mod.pct2(161 / 23505) == "0.68"            # 0,684961… %: sotto la soglia di arrotondamento
    assert mod.pct2(0.102047) == "10.20"
    st = {"x": {"n_eval_points": 10, "n_events": 1, "prevalence": 0.1}}
    assert mod.check_section7(st, {"x": (10, 1, "10.00")}) == []
    diffs = mod.check_section7(st, {"x": (10, 2, "10.00")})
    assert len(diffs) == 1 and diffs[0].startswith("x:")


def test_figure_draws_every_event_and_excluded_regions():
    mod = _script()
    rows = [(m, _labels(m), mod.eval_stats(_labels(m), W)) for m in ("m-a", "m-b")]
    fig = mod.make_figure(rows, W)
    assert mod.n_event_patches(fig) == 5 + 1
    assert [ax.get_ylabel() for ax in fig.axes] == ["m-a", "m-b"]
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert texts[0].startswith("3 eventi, ") and texts[0].endswith(" %") and "," in texts[0].split(", ")[1]
    assert texts[1].startswith("1 evento, ")


# ---------------------------------------------------------------- dataset sintetico
def _make(tmp_path):
    data = tmp_path / "data"
    for sub in ("train", "test", "test_label", "interpretation_label"):
        (data / sub).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for m, (t_tr, t_te) in LEN.items():
        np.savetxt(data / "train" / f"{m}.txt", rng.random((t_tr, N_FEAT)), delimiter=",", fmt="%.6f")
        np.savetxt(data / "test" / f"{m}.txt", rng.random((t_te, N_FEAT)), delimiter=",", fmt="%.6f")
        np.savetxt(data / "test_label" / f"{m}.txt", _labels(m), fmt="%d")
        (data / "interpretation_label" / f"{m}.txt").write_text("1-2:1,2\n", encoding="utf-8")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "split.yaml").write_text(yaml.safe_dump({"dev": ["m-a", "m-b"], "eval": ["m-eval"]}), encoding="utf-8")
    spec = {"name": "synth", "layout": "smd_txt", "n_features": N_FEAT, "max_len_diff": 1,
            "value_range": [0.0, 1.0], "label_values": [0, 1], "split_file": "split.yaml", "hashes_file": None,
            "groups": {"1": list(LEN)}}
    (cfg / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return cfg / "spec.yaml", data


def _expected():
    out = {}
    for m in ("m-a", "m-b"):
        y = _labels(m)
        lo, hi = W - 1, len(y) - (W - 1)
        out[m] = (hi - lo, {"m-a": 3, "m-b": 1}[m], f"{100 * y[lo:hi].sum() / (hi - lo):.2f}")
    return out


@pytest.fixture
def synth(monkeypatch, tmp_path):
    mod = _script()
    monkeypatch.setattr(mod, "DEV_ORDER", ("m-b", "m-a"))
    monkeypatch.setattr(mod, "F8_SECTION7", _expected())
    spec, data = _make(tmp_path)
    return mod, spec, data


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


def _args(spec, data, out):
    return ["--spec", str(spec), "--data-dir", str(data), "--out", str(out)]


def test_default_order_is_the_dev_split():
    mod = _script()
    split = yaml.safe_load((ROOT / "configs" / "dev_machines.yaml").read_text(encoding="utf-8"))
    assert sorted(mod.DEV_ORDER) == sorted(split["dev"]) and len(mod.DEV_ORDER) == 6
    assert set(mod.F8_SECTION7) == set(mod.DEV_ORDER)


@pytest.mark.parametrize("order", [("m-a", "m-eval"), ("m-a",), ("m-a", "m-b", "m-eval"), ("m-a", "m-a"),
                                   ("m-a", "m-nessuna")])
def test_refuses_machines_other_than_dev_before_reading_labels(synth, monkeypatch, opened, tmp_path, order):
    mod, spec, data = synth
    monkeypatch.setattr(mod, "DEV_ORDER", order)
    opened.clear()
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out)) == 2
    assert not out.exists()
    assert not [p for p in opened if "test_label/" in p and p.endswith(".txt")]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]


def test_section7_mismatch_stops_without_outputs(synth, monkeypatch, tmp_path, capsys):
    mod, spec, data = synth
    bad = dict(mod.F8_SECTION7)
    n, e, p = bad["m-a"]
    bad["m-a"] = (n, e + 1, p)
    monkeypatch.setattr(mod, "F8_SECTION7", bad)
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out)) == 3
    assert not out.exists()
    assert "m-a: calcolato" in capsys.readouterr().err


def test_dev_run_outputs_and_reads_only_dev_files(synth, opened, tmp_path):
    mod, spec, data = synth
    opened.clear()
    out = tmp_path / "out"
    assert mod.main(_args(spec, data, out)) == 0

    assert any(p.endswith("test_label/m-a.txt") for p in opened)
    assert any(p.endswith("test_label/m-b.txt") for p in opened)
    assert not [p for p in opened if "interpretation_label" in p]
    assert not [p for p in opened if p.endswith("/m-eval.txt")]

    assert {p.name for p in out.iterdir()} == {"smd_eventi.pdf", "smd_eventi.png", "info.json"}
    pdf = (out / "smd_eventi.pdf").read_bytes()
    assert pdf[:5] == b"%PDF-"
    assert b"/Producer" not in pdf and b"/Creator" not in pdf and b"/CreationDate" not in pdf
    assert (out / "smd_eventi.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["machines"] == ["m-b", "m-a"]
    assert info["window_size"] == W and info["excluded_each_side"] == W - 1
    a = info["per_machine"]["m-a"]
    y = _labels("m-a")
    lo, hi = W - 1, len(y) - (W - 1)
    assert a["eval_region"] == [lo, hi] and a["n_eval_points"] == hi - lo
    assert a["n_events"] == 3 and a["n_events_test"] == 5 and a["n_test"] == 401
    assert a["prevalence"] == pytest.approx(y[lo:hi].sum() / (hi - lo))
    assert a["prevalence_4dp"] == round(a["prevalence"], 4)
    assert a["prevalence_pct_2dp"] == _expected()["m-a"][2]
    assert a["events_test"] == [[50, 60], [95, 110], [200, 201], [295, 305], [395, 401]]
    assert a["data_version"].startswith("dv1-") and a["labels_version"].startswith("lv1-")
    assert info["per_machine"]["m-b"]["n_events"] == 1
    assert info["section7_check"]["passed"] is True
    assert info["n_event_patches"] == 6
    assert "commit" in info["git"] and "dirty" in info["git"]


def test_refuses_existing_output_dir(synth, tmp_path):
    mod, spec, data = synth
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert mod.main(_args(spec, data, out)) == 2
    assert [p.name for p in out.iterdir()] == ["keep.txt"]
