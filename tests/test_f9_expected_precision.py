"""
F9 passo 7: precisione attesa degli IC di RQ2 (``src/planning/precision.py``, ``scripts/f9_expected_precision.py``;
piano approvato il 2026-12-01, D-30, D-36, D-76).

Dati sintetici (D-16) e sola lettura di config: proprietà del metodo usate dal piano (linearità in σ, invarianza per
spostamenti globali e di gruppo) verificate con ``bootstrap_t_interval`` vero; metodo chiamato senza copie; generatore
uguale a ``scripts/sim_ci_methods.py``; riproducibilità; σ* coerente; stati delle repliche contati (degenerate,
error), mai esclusi in silenzio; script con i rifiuti (uscita esistente, albero modificato, macchine non dev) e
nessuna colonna di probabilità degli esiti.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.planning import precision as pr
from src.stats import bootstrap as bs
from src.tuning import grid as tg
from tests.fixtures.git_repo import make_repo

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"1": 6, "2": 7, "3": 9}
SMALL = {"r_main": 40, "r_grid": 10, "n_boot": 500}


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def setup():
    groups = pr.synthetic_groups(SIZES)
    return groups, bs.resample_indices(groups, 2000, 7)


# ------------------------------------------------------------------ disegno
def test_eval_group_sizes_from_config_are_6_7_9():
    script = _load_script("f9_expected_precision")
    groups = script.dataset_groups(ROOT / "configs" / "datasets")
    assert pr.eval_group_sizes(groups, tg.load_dev_machines()) == SIZES


def test_eval_group_sizes_defect_unknown_dev_machine():
    with pytest.raises(ValueError, match="fuori dai gruppi"):
        pr.eval_group_sizes({"1": ["a", "b"]}, ["z"])


def test_synthetic_groups_follow_the_canonical_order():
    g = pr.synthetic_groups(SIZES)
    assert len(g) == 22 and list(g) == bs.canonical_order(g)


def test_hetero_scales_pool_to_one():
    sc = pr.hetero_scales(SIZES)
    pooled = math.sqrt(sum((SIZES[h] - 1) * sc[h] ** 2 for h in SIZES) / sum(n - 1 for n in SIZES.values()))
    assert pooled == pytest.approx(1.0, rel=1e-12)
    assert sc["2"] == pytest.approx(1 / 1.437, rel=1e-3)
    assert sc["3"] / sc["1"] == pytest.approx(4.0)


def test_generator_matches_sim_ci_methods():
    sim = _load_script("sim_ci_methods")
    assert pr.HETERO_RATIOS == sim.SIGMA and pr.LEVEL == pytest.approx(sim.LEVEL_OP)
    for mine, theirs in (("normal", "normal"), ("t3", "heavy"), ("lognormal", "skewed")):
        a = pr.unit_noise(mine, np.random.default_rng(11), 50)
        rng = np.random.default_rng(11)
        b = np.array([sim.noise(theirs, rng) for _ in range(50)])
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def test_unit_noise_has_unit_variance_and_zero_mean():
    rng = np.random.default_rng(3)
    for shape in ("normal", "lognormal"):
        x = pr.unit_noise(shape, rng, 400_000)
        assert abs(x.mean()) < 0.02 and x.var() == pytest.approx(1.0, abs=0.05), shape
    with pytest.raises(ValueError):
        pr.unit_noise("cauchy", rng, 3)


def test_standardized_same_stream_for_any_sigma_and_shape_specific():
    a = pr.standardized("normal", SIZES, 5, 1)
    assert np.array_equal(a, pr.standardized("normal", SIZES, 5, 1))
    assert not np.array_equal(a, pr.standardized("t3", SIZES, 5, 1))
    # hetero = normale del proprio flusso × scala del gruppo (ordine canonico)
    h = pr.standardized("hetero", SIZES, 3, 1)
    groups = pr.synthetic_groups(SIZES)
    g = np.array([groups[m] for m in bs.canonical_order(groups)])
    sc = pr.hetero_scales(SIZES)
    rng = np.random.default_rng([1, pr.SHAPES.index("hetero")])
    want = np.stack([rng.standard_normal(22) for _ in range(3)]) * np.array([sc[x] for x in g])
    np.testing.assert_array_equal(h, want)


# ------------------------------------------------------------------ proprietà del metodo (bootstrap vero)
def test_half_width_scales_exactly_with_sigma(setup):
    groups, idx = setup
    d = pr.standardized("normal", SIZES, 1, 5)[0]
    h1 = pr.interval(d, groups, idx)["h"]
    for s in (0.02, 0.3, 7.0):
        assert pr.interval(s * d, groups, idx)["h"] == pytest.approx(s * h1, rel=1e-12)


def test_half_width_invariant_to_global_and_group_shifts(setup):
    groups, idx = setup
    d = pr.standardized("t3", SIZES, 1, 6)[0]
    g = np.array([groups[m] for m in bs.canonical_order(groups)])
    h = pr.interval(d, groups, idx)["h"]
    shift = np.select([g == "1", g == "2", g == "3"], [-0.3, 0.1, 0.4])
    assert pr.interval(d + 0.2, groups, idx)["h"] == pytest.approx(h, rel=1e-9)
    assert pr.interval(d + shift, groups, idx)["h"] == pytest.approx(h, rel=1e-9)


def test_run_calls_the_unmodified_bootstrap_functions(monkeypatch):
    calls = {"idx": 0, "ci": 0}
    real_idx, real_ci = bs.resample_indices, bs.bootstrap_t_interval

    def spy_idx(*a, **k):
        calls["idx"] += 1
        return real_idx(*a, **k)

    def spy_ci(*a, **k):
        calls["ci"] += 1
        return real_ci(*a, **k)

    monkeypatch.setattr(bs, "resample_indices", spy_idx)
    monkeypatch.setattr(bs, "bootstrap_t_interval", spy_ci)
    reps, _, info = pr.run(SIZES, **SMALL)
    assert calls["idx"] == 1                                    # una sola matrice, condivisa
    assert calls["ci"] == len(reps) == 4 * 40 + 9 * 10
    assert info["design"]["level"] == pytest.approx(1 - 0.05 / 3)


# ------------------------------------------------------------------ stati delle repliche
def test_degenerate_replicate_is_kept_with_zero_half_width(setup):
    groups, idx = setup
    g = np.array([groups[m] for m in bs.canonical_order(groups)])
    d = np.select([g == "1", g == "2", g == "3"], [0.1, -0.2, 0.3])        # costanti negli strati: SE = 0
    r = pr.interval(d, groups, idx)
    assert r["status"] == "degenerate" and r["h"] == 0.0
    summ = pr.summarize(pd.DataFrame([{"shape": "x", "sigma": 1.0, "rep": 0, **r}]))
    assert summ.loc[0, "n_degenerate"] == 1 and summ.loc[0, "n_with_ci"] == 1 and summ.loc[0, "mean_h"] == 0.0


def test_error_replicate_is_counted_not_silently_dropped(monkeypatch):
    real = bs.bootstrap_t_interval
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] % 7 == 0:
            raise bs.BootstrapError("simulato: repliche con SE* = 0")
        return real(*a, **k)

    monkeypatch.setattr(bs, "bootstrap_t_interval", flaky)
    reps, summ, _ = pr.run(SIZES, shapes=("normal",), sigma_grid=(), **{**SMALL, "r_grid": 0})
    row = summ.iloc[0]
    assert row["n_error"] == (reps["status"] == "error").sum() > 0
    assert row["n_bootstrap_t"] + row["n_error"] == row["n_rep"] == 40
    assert row["n_with_ci"] == row["n_bootstrap_t"]
    assert reps.loc[reps["status"] == "error", "error"].str.contains("SE\\* = 0").all()


def _mixed_reps():
    """Forma 'x' a σ = 1: 2 bootstrap_t (h 0,4 e 0,6), 1 degenerate (h = 0), 1 error; forma 'y' senza problemi."""
    rows = [("x", "bootstrap_t", 0.4), ("x", "bootstrap_t", 0.6), ("x", "degenerate", 0.0), ("x", "error", np.nan),
            ("y", "bootstrap_t", 0.5), ("y", "bootstrap_t", 0.5)]
    return pd.DataFrame([{"shape": s, "sigma": 1.0, "rep": i, "status": st, "theta_hat": 0.0, "lower": -h,
                          "upper": h, "h": h, "d_lower": h, "d_upper": h, "error": ""}
                         for i, (s, st, h) in enumerate(rows)])


def test_versions_with_and_without_degenerate(script):
    summ = pr.summarize(_mixed_reps())
    x = summ.set_index("shape").loc["x"]
    assert x["mean_h"] == pytest.approx(1.0 / 3) and x["mean_h_excl_degenerate"] == pytest.approx(0.5)
    assert (x["n_degenerate"], x["n_error"], x["n_with_ci"]) == (1, 1, 3)
    kap = pr.kappa(summ)
    assert kap["x"]["sigma_star_mean"] == pytest.approx(0.15)
    assert kap["x"]["sigma_star_mean_excl_degenerate"] == pytest.approx(0.1)
    text = "\n".join(script.bad_replicates_section(summ, kap))
    assert "degenerate 1 e in errore 1 su 6" in text
    assert "| x | 1.000 | 1 | 1 | 0.3333 | 0.5000 |" in text and "| x | 0.1500 | 0.1000 |" in text
    assert "| y |" not in text                                   # solo forme e σ con repliche problematiche


def test_no_bad_replicates_is_stated_explicitly(script):
    summ = pr.summarize(_mixed_reps()[lambda d: d["shape"] == "y"])
    text = "\n".join(script.bad_replicates_section(summ, pr.kappa(summ)))
    assert text.startswith("Nessuna replica degenerate né in errore (0 su 2")


# ------------------------------------------------------------------ riproducibilità e coerenza
def test_run_is_reproducible():
    a = pr.run(SIZES, **SMALL)
    b = pr.run(SIZES, **SMALL)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    assert a[2] == b[2]


def test_sigma_star_is_delta_over_kappa_and_linearity_holds():
    reps, summ, info = pr.run(SIZES, **SMALL)
    assert info["linearity_max_rel_error"] < 1e-12
    for shape, k in info["kappa"].items():
        assert k["sigma_star_mean"] == pytest.approx(pr.DELTA / k["kappa_mean"], rel=1e-15)
    # a σ = σ* la media di h sulle stesse repliche vale δ
    groups = pr.synthetic_groups(SIZES)
    idx = bs.resample_indices(groups, SMALL["n_boot"], pr.SEED_INDICES)
    z = pr.standardized("normal", SIZES, SMALL["r_main"], pr.SEED_DATA)
    s_star = info["kappa"]["normal"]["sigma_star_mean"]
    assert pr.replicate("normal", s_star, z, groups, idx)["h"].mean() == pytest.approx(pr.DELTA, rel=1e-12)


def test_run_defect_grid_larger_than_main():
    with pytest.raises(ValueError):
        pr.run(SIZES, r_main=5, r_grid=6, n_boot=100)


def test_no_outcome_probability_columns():
    reps, summ, info = pr.run(SIZES, **SMALL)
    names = " ".join(list(reps.columns) + list(summ.columns) + list(info)).lower()
    for bad in ("prob", "power", "coverage", "equivalen", "superior", "inferior", "outcome", "esito"):
        assert bad not in names, bad


# ------------------------------------------------------------------ σ delle dev
def test_sd_summary_total_within_and_chi2_ci():
    deltas = {"a": 0.1, "b": 0.3, "c": -0.2, "d": 0.0, "e": 0.5, "f": 0.1}
    groups = {"a": "1", "b": "1", "c": "2", "d": "2", "e": "3", "f": "3"}
    s = pr.sd_summary(deltas, groups)
    d = np.array(list(deltas.values()))
    assert s["sd_total"] == pytest.approx(d.std(ddof=1)) and s["df_total"] == 5 and s["df_within"] == 3
    assert s["sd_within"] == pytest.approx(math.sqrt((0.02 + 0.02 + 0.08) / 3))
    assert s["sd_total_ci_lower"] / s["sd_total"] == pytest.approx(0.6242, abs=1e-4)
    assert s["sd_total_ci_upper"] / s["sd_total"] == pytest.approx(2.4526, abs=1e-4)
    assert s["sd_within_ci_upper"] / s["sd_within"] == pytest.approx(3.7285, abs=1e-4)
    with pytest.raises(ValueError):
        pr.sd_summary({**deltas, "a": float("nan")}, groups)


def _fake_dl():
    rows = []
    for model in ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster"):
        for i, m in enumerate(("machine-1-1", "machine-1-7", "machine-2-6", "machine-2-8", "machine-3-11",
                               "machine-3-8")):
            rows.append({"metric": "ap_norm", "model": model, "reference": "pca", "machine": m,
                         "delta_60_20_20": 0.01 * (i - 2.5), "delta_70_15_15": 0.02 * (i - 2.5)})
        rows.append({"metric": "roc_auc", "model": model, "reference": "pca", "machine": "machine-1-1",
                     "delta_60_20_20": 9.0, "delta_70_15_15": 9.0})
    return pd.DataFrame(rows)


def test_dev_sd_table_uses_ap_norm_only_and_both_splits():
    groups = {m: m.split("-")[1] for m in _fake_dl()["machine"].unique()}
    t = pr.dev_sd_table(_fake_dl(), groups)
    assert len(t) == 6 and set(t["split"]) == {"60_20_20", "70_15_15"} and (t["metric"] == "ap_norm").all()
    assert set(t["pair"]) == {"conv_autoencoder - pca", "lstm_autoencoder - pca", "lstm_forecaster - pca"}


# ------------------------------------------------------------------ script
@pytest.fixture()
def script():
    return _load_script("f9_expected_precision")


def _args(tmp_path, repo, out="out", extra=()):
    return ["--out", str(tmp_path / out), "--repo-root", str(repo), "--r-main", "20", "--r-grid", "5",
            "--n-boot", "300", *extra]


def test_script_refuses_existing_output(script, tmp_path):
    (tmp_path / "out").mkdir()
    assert script.main(_args(tmp_path, make_repo(tmp_path / "repo"))) == 2


def test_script_refuses_dirty_tree(script, tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / "nuovo.txt").write_text("x", encoding="utf-8")
    assert script.main(_args(tmp_path, repo)) == 2
    assert not (tmp_path / "out").exists()


def test_script_refuses_non_dev_before_reading(script, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(script.sc, "non_dev_machines", lambda *a, **k: ["split_x.yaml: machine-1-2 non dev"])
    monkeypatch.setattr(script, "load_dev_deltas", lambda args: called.append(1))
    assert script.main(_args(tmp_path, make_repo(tmp_path / "repo"))) == 2
    assert not called and not (tmp_path / "out").exists()


def test_script_failed_checks_exit_1(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "load_dev_deltas", lambda args: (None, None, ["fit_payload diversi"]))
    assert script.main(_args(tmp_path, make_repo(tmp_path / "repo"))) == 1
    assert not (tmp_path / "out").exists()


def test_script_writes_outputs(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "load_dev_deltas", lambda args: (_fake_dl(), {"analysis_60_20_20": "x"}, []))
    assert script.main(_args(tmp_path, make_repo(tmp_path / "repo"))) == 0
    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {"precision.csv", "replicates.csv.gz", "kappa.json", "dev_sd.csv",
                                                "report.md"}
    summ = pd.read_csv(out / "precision.csv")
    assert set(summ["shape"]) == set(pr.SHAPES) and len(summ) == 4 + len(pr.SIGMA_GRID)
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "σ*" in text and "non può cambiare δ, α, m" in text
    assert "## Repliche degenerate o in errore" in text and "Nessuna replica degenerate né in errore" in text
