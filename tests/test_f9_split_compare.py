"""
F9 passo 5: confronto descrittivo dello split (``src/tuning/split_compare.py``, ``scripts/f9_split_compare.py``;
D-46, D-41, D-69).

Tabelle sintetiche in memoria con numeri scritti a mano per la lettura (media sui seed, Δ, segni, |Δ| e deviazione
standard tra seed, Δ(DL − PCA) e attraversamento di ±δ, addestrato − non addestrato) e prove di difetto per ogni
controllo preliminare (payload, identità con gli slot, posizioni). Le posizioni si ricalcolano sul dataset sintetico
in ``tmp_path``. Il test end-to-end (``slow``) fa fit e analisi sintetici, selezione e confronto. Nessun dato reale.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.tuning import split_compare as sc
from src.tuning import split_variant as sv

ROOT = Path(__file__).resolve().parents[1]
A, B = sc.LABELS
MACHINES = ("m-1", "m-2")
SEEDS = (42, 43, 44)
COMBO = {"pca": ("last", "top5", "std"), "conv_autoencoder": ("last", "max", "robust"),
         "conv_autoencoder_untrained": ("last", "max", "robust"), "lstm_forecaster": ("last", "top5", "robust")}
DECOY = ("last", "mean", "none")                     # combinazione non selezionata: non deve entrare nella lettura
DET = {"pca": True, "conv_autoencoder": False, "conv_autoencoder_untrained": False, "lstm_forecaster": False}


def _selected():
    sc_ = {m: dict(zip(("window_time_agg", "sensor_agg", "normalizer"), c)) for m, c in COMBO.items()}
    return sv.Selected(
        selected={"pca": {"slot": 1, "params": {"n_components": 0.9}, "scoring": sc_["pca"]},
                  "conv_autoencoder": {"slot": 2, "params": {"channels": [4], "latent_dim": 2},
                                       "scoring": sc_["conv_autoencoder"]},
                  "lstm_forecaster": {"slot": 1, "params": {"hidden_dim": 4}, "scoring": sc_["lstm_forecaster"]}},
        derived={"conv_autoencoder_untrained": {"from": "conv_autoencoder", "slot": 2,
                                                "params": {"channels": [4], "latent_dim": 2, "score_batch_size": 64},
                                                "scoring": sc_["conv_autoencoder_untrained"]}},
        provenance={}, sha256="x")


def _cfg(fractions):
    split = {"mode": "split3", "fractions": list(fractions)}
    return SimpleNamespace(training=SimpleNamespace(max_epochs=100, patience=10),
                           split=SimpleNamespace(fit_payload=lambda: dict(split)), store_root="unused")


def _key(label, model, machine, seed):
    return f"{label}-{model}-{machine}-{seed}"


def make(label, value, *, failed=(), fractions=None, measure=(1000, 3, 0.05)):
    """AnalysisData sintetica: ``value(model, machine, seed, metric)`` dà il valore della riga selezionata."""
    fractions = fractions or (sv.CANONICAL_FRACTIONS if label == A else sv.VARIANT_FRACTIONS)
    fits, free, payloads = [], [], {}
    for model, det in DET.items():
        for m in MACHINES:
            for s in (SEEDS[:1] if det else SEEDS):
                k = _key(label, model, m, s)
                status = "failed" if (model, m, s) in failed else "complete"
                fits.append({"fit_key": k, "model": model, "machine": m, "seed": s, "deterministic": det,
                             "status": status, "best_epoch": 95 if not det else None,
                             "stopped_epoch": 100 if not det else None, "n_fit_windows": 10, "n_es_windows": 3,
                             "n_cal_windows": 3})
                payloads[k] = {"machine": m, "model": {"name": model}, "seed": None if det else s,
                               "split": {"mode": "split3", "fractions": list(fractions)}}
                if status != "complete":
                    continue
                for metric in sc.METRICS:
                    for combo, v in ((COMBO[model], value(model, m, s, metric)), (DECOY, 99.0)):
                        free.append({"fit_key": k, "model": model, "machine": m, "seed": s, "metric": metric,
                                     "value": v, "scenario": "primary", "ts_agg": "last", "diagnostic": False,
                                     "window_time_agg": combo[0], "sensor_agg": combo[1], "normalizer": combo[2],
                                     "nan_reason": None if np.isfinite(v) else "x",
                                     "n_eval_points": measure[0], "n_events": measure[1], "prevalence": measure[2]})
    return sc.AnalysisData(label=label, experiment=f"exp-{label}", cfg=_cfg(fractions), analysis_id="aid",
                           config_sha256="c", machines=MACHINES, seeds=SEEDS, free=pd.DataFrame(free),
                           fits=pd.DataFrame(fits), payloads=payloads, git={"commit": "abc", "dirty": False})


BASE = {"pca": 0.50, "conv_autoencoder": 0.60, "conv_autoencoder_untrained": 0.40, "lstm_forecaster": 0.52}


def val_a(model, m, s, metric):
    seed_off = {42: -0.01, 43: 0.0, 44: 0.01}[s] if not DET[model] else 0.0
    return BASE[model] + (0.02 if m == "m-2" else 0.0) + seed_off


def val_b(model, m, s, metric):
    shift = {"pca": 0.01, "conv_autoencoder": -0.08, "conv_autoencoder_untrained": 0.0, "lstm_forecaster": 0.03}
    return val_a(model, m, s, metric) + shift[model]


# ------------------------------------------------------------------ lettura
def test_machine_values_use_only_the_selected_scoring_and_seed_means():
    mv = sc.machine_values(make(A, val_a), _selected())
    r = mv[(mv["model"] == "conv_autoencoder") & (mv["metric"] == "ap_norm") & (mv["machine"] == "m-2")].iloc[0]
    assert r["value"] == pytest.approx(0.62) and r["n_fits"] == 3 and r["n_nan"] == 0
    assert r["seed_sd"] == pytest.approx(0.01)                              # ddof = 1 su (−0,01, 0, 0,01)
    p = mv[(mv["model"] == "pca") & (mv["metric"] == "ap_norm") & (mv["machine"] == "m-1")].iloc[0]
    assert p["value"] == pytest.approx(0.50) and p["n_fits"] == 1 and np.isnan(p["seed_sd"])   # non addestrato
    u = mv[(mv["model"] == "conv_autoencoder_untrained")].iloc[0]
    assert np.isnan(u["seed_sd"])                                           # solo gli addestrati
    assert (mv["value"] < 90).all()                                         # la combinazione esca non entra


def test_failed_fit_and_nan_propagate_to_the_machine_value():
    d = make(A, lambda *a: float("nan") if a[:3] == ("lstm_forecaster", "m-1", 43) else val_a(*a),
             failed={("conv_autoencoder", "m-2", 44)})
    mv = sc.machine_values(d, _selected())
    f = mv[(mv["model"] == "lstm_forecaster") & (mv["machine"] == "m-1") & (mv["metric"] == "ap")].iloc[0]
    assert np.isnan(f["value"]) and f["n_nan"] == 1 and f["n_failed"] == 0
    c = mv[(mv["model"] == "conv_autoencoder") & (mv["machine"] == "m-2") & (mv["metric"] == "ap")].iloc[0]
    assert np.isnan(c["value"]) and c["n_failed"] == 1 and np.isnan(c["seed_sd"])


def test_defect_missing_row_or_missing_fit_is_an_error():
    d = make(A, val_a)
    d.free = d.free[~((d.free["fit_key"] == _key(A, "pca", "m-1", 42)) & (d.free["metric"] == "roc_auc")
                      & (d.free["sensor_agg"] == "top5"))]
    with pytest.raises(sc.CompareError, match="mancante"):
        sc.machine_values(d, _selected())
    d = make(A, val_a)
    d.fits = d.fits[d.fits["fit_key"] != _key(A, "conv_autoencoder", "m-1", 43)]
    with pytest.raises(sc.CompareError, match="attesi 3"):
        sc.machine_values(d, _selected())


def _pm():
    s = _selected()
    return sc.per_machine({A: sc.machine_values(make(A, val_a), s), B: sc.machine_values(make(B, val_b), s)})


def test_summary_by_hand():
    summ = sc.summary(_pm())
    r = summ[(summ["model"] == "conv_autoencoder") & (summ["metric"] == "ap_norm")].iloc[0]
    assert r[f"mean_{A}"] == pytest.approx(0.61) and r[f"mean_{B}"] == pytest.approx(0.53)
    assert r["delta_of_means"] == pytest.approx(-0.08) and r["median_delta"] == pytest.approx(-0.08)
    assert (r["n_pos"], r["n_neg"], r["n_zero"], r["n_delta_nan"]) == (0, 2, 0, 0)
    assert r["median_abs_delta"] == pytest.approx(0.08)
    assert r[f"median_seed_sd_{A}"] == pytest.approx(0.01) and r[f"median_seed_sd_{B}"] == pytest.approx(0.01)
    p = summ[(summ["model"] == "pca") & (summ["metric"] == "ap_norm")].iloc[0]
    assert p["delta_of_means"] == pytest.approx(0.01) and p["n_pos"] == 2
    assert np.isnan(p["median_abs_delta"]) and np.isnan(p[f"median_seed_sd_{A}"])      # pca non addestrata
    u = summ[(summ["model"] == "conv_autoencoder_untrained") & (summ["metric"] == "ap_norm")].iloc[0]
    assert u["n_zero"] == 2 and np.isnan(u["median_abs_delta"])


def test_dl_vs_pca_by_hand_and_delta_crossings():
    mach, summ = sc.dl_vs_pca(_pm(), delta=0.05)
    c = summ[(summ["model"] == "conv_autoencoder") & (summ["metric"] == "ap_norm")].iloc[0]
    # 60/20/20: 0,61 − 0,51 = 0,10; 70/15/15: 0,53 − 0,52 = 0,01 → attraversa +δ, segno invariato
    assert c[f"mean_delta_{A}"] == pytest.approx(0.10) and c[f"mean_delta_{B}"] == pytest.approx(0.01)
    assert c["crosses_plus_delta"] and not c["crosses_minus_delta"] and not c["sign_changed"]
    assert c["n_machines_crossing_plus_delta"] == 2
    f = summ[(summ["model"] == "lstm_forecaster") & (summ["metric"] == "ap_norm")].iloc[0]
    assert f[f"mean_delta_{A}"] == pytest.approx(0.02) and f[f"mean_delta_{B}"] == pytest.approx(0.04)
    assert not f["crosses_plus_delta"] and not f["sign_changed"]
    assert set(summ["model"]) == {"conv_autoencoder", "lstm_forecaster"}     # lstm_autoencoder assente: saltato
    assert set(mach["reference"]) == {"pca"}


def test_crossing_rule_edges():
    assert sc._crosses(0.06, 0.04, 0.05) and sc._crosses(-0.06, -0.04, -0.05)
    assert not sc._crosses(0.05, 0.04, 0.05)                 # uguale a δ: non attraversa (parti opposte strette)
    assert not sc._crosses(float("nan"), 0.0, 0.05)


def test_trained_vs_untrained_paired_by_seed():
    s = _selected()
    d = {A: make(A, val_a), B: make(B, val_b)}
    mach, summ = sc.trained_vs_untrained(d, s)
    r = summ[summ["metric"] == "ap_norm"].iloc[0]
    assert r[f"mean_diff_{A}"] == pytest.approx(0.20) and r[f"mean_diff_{B}"] == pytest.approx(0.12)
    d[A] = make(A, val_a, failed={("conv_autoencoder_untrained", "m-1", 42)})
    mach, _ = sc.trained_vs_untrained(d, s)
    m1 = mach[(mach["machine"] == "m-1") & (mach["metric"] == "ap")].iloc[0]
    assert np.isnan(m1[f"diff_{A}"])                                         # coppia mancante → NaN, nessuna imputazione


def test_fits_diagnostics_counts_cap_with_d39_rule():
    diag = sc.fits_diagnostics({A: make(A, val_a)})
    c = diag[diag["model"] == "conv_autoencoder"].iloc[0]
    assert c["n_fits"] == 6 and c["n_at_cap"] == 6 and c["median_stopped_epoch"] == 100   # 100 − 95 < 10
    d = make(A, val_a)
    d.fits.loc[d.fits["model"] == "conv_autoencoder", "best_epoch"] = 90                  # 100 − 90 = 10: non al tetto
    assert sc.fits_diagnostics({A: d}).set_index("model").loc["conv_autoencoder", "n_at_cap"] == 0


# ------------------------------------------------------------------ controlli 2 e 3
def test_payloads_differing_only_in_split_pass_and_defects_fail():
    a, b = make(A, val_a), make(B, val_b)
    assert sc.check_payloads(a, b) == []
    k = _key(B, "lstm_forecaster", "m-1", 42)
    b.payloads[k] = {**b.payloads[k], "model": {"name": "lstm_forecaster", "params": {"hidden_dim": 8}}}
    assert any("anche in ['model']" in f for f in sc.check_payloads(a, b))
    b2 = make(B, val_b, fractions=sv.CANONICAL_FRACTIONS)
    assert any("split uguale" in f for f in sc.check_payloads(a, b2))
    b3 = make(B, val_b)
    b3.fits = b3.fits[b3.fits["model"] != "pca"]
    assert any("fit diversi" in f for f in sc.check_payloads(a, b3))


def _as_slot(d, models):
    s = copy.deepcopy(d)
    s.free = s.free[s.free["model"].isin(models)].copy()
    s.fits = s.fits[s.fits["model"].isin(models)].copy()
    return s


def test_selection_identity_and_defects():
    sel_ = _selected()
    a = make(A, val_a)
    slots = {1: _as_slot(a, ["pca", "lstm_forecaster"]), 2: _as_slot(a, ["conv_autoencoder"])}
    fail, n = sc.check_selection_identity(a, slots, sel_)
    assert fail == [] and n > 0
    bad = copy.deepcopy(slots)
    i = bad[2].free.index[0]
    bad[2].free.loc[i, "value"] = np.nextafter(bad[2].free.loc[i, "value"], 1.0)    # 1 ulp
    assert any("bit a bit" in f for f in sc.check_selection_identity(a, bad, sel_)[0])
    bad = copy.deepcopy(slots)
    bad[1].free = bad[1].free.iloc[1:]
    assert any("in uno solo" in f for f in sc.check_selection_identity(a, bad, sel_)[0])
    bad = copy.deepcopy(slots)
    bad[1].fits.loc[bad[1].fits.index[0], "fit_key"] = "altro"
    assert any("fit_key" in f for f in sc.check_selection_identity(a, bad, sel_)[0])
    bad = copy.deepcopy(slots)
    bad[2].free.loc[bad[2].free.index[0], "n_events"] = 4
    assert any("bit a bit" in f for f in sc.check_selection_identity(a, bad, sel_)[0])


# ------------------------------------------------------------------ controllo 4: posizioni
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    from src.utils.config import load_experiment
    from tests.fixtures.datasets import SYNTH_DEV, write_synth_dataset
    from tests.fixtures.f5 import synth_spec
    root = tmp_path_factory.mktemp("pos")
    paths = write_synth_dataset(root / "synth")
    cfgs = {}
    for lab, fr in ((A, sv.CANONICAL_FRACTIONS), (B, sv.VARIANT_FRACTIONS)):
        spec = synth_spec(str(paths["data"]), str(root / "store"), mode="split3")
        spec["split"]["fractions"] = list(fr)
        spec["data"]["machines"] = list(SYNTH_DEV)
        p = root / f"{lab}.yaml"
        p.write_text(yaml.safe_dump(spec), encoding="utf-8")
        cfgs[lab] = load_experiment(p)
    return cfgs, paths["spec"].parent


def test_positions_are_recomputed_and_equal_between_splits(synth):
    cfgs, ds = synth
    pos, measures, facts, fail = sc.recompute_positions(cfgs, ds)
    assert fail == []
    assert set(pos["scenario"]) == {"primary", "test_context"} and len(facts) == 1
    m = next(iter(facts))
    w = cfgs[A].windows.window_size
    assert facts[m]["context"] == (facts[m]["n_train"] - (w - 1), facts[m]["n_train"])
    prim = pos[pos["scenario"] == "primary"].iloc[0]
    assert (prim["eval_start"], prim["eval_stop"]) == (w - 1, facts[m]["n_test"] - w + 1)
    assert prim["n_events"] == len(prim["events"].split(";")) >= 1
    assert prim[f"fit_{A}"] != prim[f"fit_{B}"]                              # i segmenti di fit cambiano davvero


def test_defect_positions_differ_when_window_differs(synth):
    cfgs, ds = synth
    bad = dict(cfgs)
    bad[B] = copy.deepcopy(cfgs[B])
    object.__setattr__(bad[B].windows, "window_size", cfgs[A].windows.window_size + 1)
    _, _, _, fail = sc.recompute_positions(bad, ds)
    assert any("maschera" in f for f in fail) and any("context" in f for f in fail)


def test_table_positions_link_and_defect(synth):
    cfgs, ds = synth
    _, measures, _, _ = sc.recompute_positions(cfgs, ds)
    (m, scen), want = next((k, v) for k, v in measures.items() if k[1] == "primary")
    d = make(A, val_a, measure=(want["n_eval_points"], want["n_events"], want["prevalence"]))
    d.free["machine"] = m
    assert sc.check_table_positions(d, {k: v for k, v in measures.items() if k[0] == m}) == []
    d.free.loc[d.free.index[0], "n_events"] = want["n_events"] + 1
    assert any("diversi dai ricalcolati" in f for f in sc.check_table_positions(d, measures))


# ------------------------------------------------------------------ D-08: solo macchine dev
TDIR = ROOT / "configs" / "experiments" / "tuning"


def _split_dir(tmp_path, machines):
    """Copia delle config vere degli split con ``data.machines`` sostituito nella seconda."""
    d = tmp_path / "tuning"
    d.mkdir()
    for i, f in enumerate(sv.SPLITS):
        raw = yaml.safe_load((TDIR / f).read_text(encoding="utf-8"))
        if i == 1:
            raw["data"]["machines"] = machines
        (d / f).write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return d


def test_real_split_configs_have_only_dev_machines():
    from src.tuning import grid as tg
    assert sc.non_dev_machines(TDIR, tg.load_dev_machines(), tg.DEFAULT_BASE) == []


@pytest.mark.parametrize("machines, bad", [
    (["machine-1-1", "machine-1-2"], "machine-1-2"),          # machine-1-2: macchina di valutazione (D-51)
    ("eval", "eval"),
])
def test_defect_non_dev_machines_are_reported(tmp_path, machines, bad):
    from src.tuning import grid as tg
    out = sc.non_dev_machines(_split_dir(tmp_path, machines), tg.load_dev_machines(), tg.DEFAULT_BASE)
    assert len(out) == 1 and "split_70_15_15.yaml" in out[0] and bad in out[0]
    assert "machine-1-2" not in tg.load_dev_machines()


def test_defect_script_refuses_non_dev_before_reading_anything(tmp_path):
    from tests.fixtures.git_repo import make_repo
    repo = make_repo(tmp_path / "repo")
    tdir = _split_dir(tmp_path, ["machine-1-1", "machine-1-2"])
    out = tmp_path / "rep"
    # selected.yaml e cartella dei dataset inesistenti: se lo script leggesse qualcosa fallirebbe con un altro errore
    r = _script("f9_split_compare.py", "--out", out, "--tuning-dir", tdir, "--repo-root", repo,
                "--selected", tmp_path / "manca.yaml", "--datasets-dir", tmp_path / "manca")
    assert r.returncode == 2 and "macchine non dev" in r.stderr and "machine-1-2" in r.stderr, (r.stdout, r.stderr)
    assert not out.exists()


# ------------------------------------------------------------------ end-to-end (sintetico)
def _script(name, *args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True,
                          encoding="utf-8", env=env)


@pytest.mark.slow
def test_end_to_end_on_synthetic_fits(tmp_path):
    from src.pipeline import analyze as an
    from src.pipeline import fit as fitmod
    from src.tuning import grid as tg
    from tests.fixtures.datasets import SYNTH_DEV, write_synth_dataset
    from tests.fixtures.f5 import synth_spec
    from tests.fixtures.git_repo import git, make_repo
    from tests.test_f9_selection import small_grid_raw

    plan = ROOT / "configs" / "analysis" / "tuning.yaml"
    paths = write_synth_dataset(tmp_path / "synth")
    repo = make_repo(tmp_path / "repo")
    store = tmp_path / "store"
    spec = synth_spec(str(paths["data"]), str(store), mode="split3", seeds=(42, 43))
    base = {k: spec[k] for k in tg.BASE_BLOCKS}
    base["data"] = {"dataset": spec["data"]["dataset"], "data_dir": spec["data"]["data_dir"]}
    base["training"].update(max_epochs=1, patience=1)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "dev.yaml").write_text(yaml.safe_dump({"dev": SYNTH_DEV, "eval": ["machine-9-2"]}), encoding="utf-8")
    raw = small_grid_raw(families=("pca", "conv_autoencoder", "lstm_forecaster", "rolling_zscore"))
    raw.update(seeds=[42, 43], store_root=str(store))
    raw["pilot"]["seeds"] = [42]
    raw["tie_break"]["complexity"]["window_size"] = base["windows"]["window_size"]
    raw["families"]["lstm_forecaster"]["points"] = [{"hidden_dim": 4}, {"hidden_dim": 2}]
    raw["families"]["conv_autoencoder"]["points"] = [{"channels": [4, 8], "latent_dim": 2},
                                                     {"channels": [4, 8], "latent_dim": 4}]
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    g = dict(grid_path=tmp_path / "grid.yaml", base_path=tmp_path / "base.yaml", dev_path=tmp_path / "dev.yaml")
    tdir = tmp_path / "tuning"
    tdir.mkdir()
    for name, text in tg.generate(**g).items():
        (tdir / name).write_text(text, encoding="utf-8")
    ds = paths["spec"].parent
    for s in (1, 2):
        fitmod.run_fit(tdir / tg.SLOT_FILE.format(s), datasets_dir=ds, repo_root=repo)
        an.run_analysis(tdir / tg.SLOT_FILE.format(s), plan, datasets_dir=ds, repo_root=repo)
    common = ["--grid", g["grid_path"], "--base", g["base_path"], "--dev", g["dev_path"], "--tuning-dir", tdir,
              "--datasets-dir", ds, "--repo-root", repo]
    selected = tmp_path / "selected.yaml"
    r = _script("f9_select.py", "--out", tmp_path / "sel_rep", "--selected", selected, *common)
    assert r.returncode == 0, (r.stdout, r.stderr)
    gen = ["--selected", selected, "--grid", g["grid_path"], "--base", g["base_path"], "--dev", g["dev_path"],
           "--out", tdir]
    assert _script("make_split_experiments.py", *gen).returncode == 0
    sel_ = sv.load_selected(selected, g["grid_path"], g["base_path"])
    assert set(sel_.derived) == {"conv_autoencoder_untrained"}

    cli = ["--selected", selected, *common]
    # prima dei run degli split: nessuna analisi → controlli falliti (codice 1)
    r = _script("f9_split_compare.py", "--out", tmp_path / "rep0", *cli)
    assert r.returncode == 1 and "attesa una sola analisi" in r.stderr
    for fname in sv.SPLITS:
        fitmod.run_fit(tdir / fname, datasets_dir=ds, repo_root=repo)
        an.run_analysis(tdir / fname, plan, datasets_dir=ds, repo_root=repo)
    out = tmp_path / "rep"
    r = _script("f9_split_compare.py", "--out", out, *cli)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert {p.name for p in out.iterdir()} == {
        "checks.json", "positions.csv", "per_machine.csv", "summary.csv", "dl_vs_pca.csv", "dl_vs_pca_machines.csv",
        "trained_vs_untrained.csv", "trained_vs_untrained_machines.csv", "fits_diagnostics.csv", "report.md"}
    summ = pd.read_csv(out / "summary.csv")
    assert set(summ["model"]) == {"pca", "conv_autoencoder", "conv_autoencoder_untrained", "lstm_forecaster",
                                  "rolling_zscore", "input_norm"}
    assert "VUS-PR" in (out / "report.md").read_text(encoding="utf-8")
    assert json.loads((out / "checks.json").read_text(encoding="utf-8"))["checks"]
    assert _script("f9_split_compare.py", "--out", out, *cli).returncode == 2          # uscita esistente

    # config dello split non uguale al generatore → codice 1
    f = tdir / list(sv.SPLITS)[1]
    text = f.read_text(encoding="utf-8")
    f.write_text(text + "\n", encoding="utf-8")
    r = _script("f9_split_compare.py", "--out", tmp_path / "rep2", *cli)
    assert r.returncode == 1 and "generatori" in r.stderr
    f.write_text(text, encoding="utf-8")
    # albero del repository modificato → codice 2
    (repo / "tracked.txt").write_text("v2\n", encoding="utf-8")
    assert _script("f9_split_compare.py", "--out", tmp_path / "rep3", *cli).returncode == 2
    git(repo, "checkout", "--", "tracked.txt")
