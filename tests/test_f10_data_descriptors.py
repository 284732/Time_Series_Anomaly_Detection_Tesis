"""
F10 passo 3: descrittori di D-43 dai dati (``q_out``, ``d_eff``), funzione pura ``machine_descriptors``
(nota del passo 3 su D-43). Solo dati sintetici.

Invarianti:
  * lo scaler canonico si fitta solo sul segmento fit;
  * nessuna label: la funzione non le riceve e il modulo non importa né il loader né il manifest;
  * es e cal non entrano;
  * il test entra solo in ``q_out``, e solo nella regione valutata (primi e ultimi W−1 punti esclusi);
  * determinismo e calcolo senza BLAS (controllo AST in ``test_f7_no_blas.py``);
  * aritmetica fissata (celle, bordi, denominatore float32(τ), ‖C‖²_F con 741 coppie per 38 sensori);
  * prove di difetto: ogni difetto plausibile fa fallire il controllo corrispondente.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.segments import segment_bounds
from src.data.windows import eval_mask
from src.pipeline import data_descriptors as dd
from src.preprocessing.scaler import SMDScaler
from src.utils.schema import SplitConfig

ROOT = Path(__file__).resolve().parents[1]
W, STEP = 10, 1
N_TRAIN, N_TEST, F = 300, 200, 5
SPLIT3 = SplitConfig("split3", None, (0.6, 0.2, 0.2))
LEGACY2 = SplitConfig("legacy2", 0.2, None)


def _data(seed=0, n_sensors=F):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.6, size=(1, n_sensors))
    train = (base + 0.1 * rng.standard_normal((N_TRAIN, n_sensors))).astype(np.float32)
    test = (base + 0.12 * rng.standard_normal((N_TEST, n_sensors))).astype(np.float32)
    return train, test


def _segs(split=SPLIT3, n_train=N_TRAIN, n_test=N_TEST):
    return segment_bounds(n_train, n_test, split, W)


def _desc(train, test, split=SPLIT3):
    return dd.machine_descriptors(train, test, _segs(split, len(train), len(test)), W, STEP)


def _values(d: "dd.MachineDescriptors") -> dict:
    return d.as_dict()


# ------------------------------------------------------------------ costanti (C3)
def test_constants_match_the_canonical_scaler_of_base_yaml():
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))["preprocessing"]
    assert dd.DESCRIPTOR_SCALER_TYPE == base["scaler_type"] == "minmax"
    assert dd.DESCRIPTOR_MIN_RANGE == base["min_range"] == 0.02
    assert dd.DESCRIPTOR_CLIP is None and base["clip"] is None
    assert dd.Q_OUT_EPSILON == 0.05
    assert dd.CONSTANTS == {"descriptor_scaler_type": "minmax", "descriptor_min_range": 0.02,
                            "descriptor_clip": None, "q_out_epsilon": 0.05}


# ------------------------------------------------------------------ scaler solo su fit
def test_scaler_is_fitted_once_and_only_on_the_fit_segment(monkeypatch):
    train, test = _data()
    seen = []
    orig = SMDScaler.fit

    def spy(self, x):
        seen.append(np.array(x, copy=True))
        return orig(self, x)

    monkeypatch.setattr(SMDScaler, "fit", spy)
    segs = _segs()
    dd.machine_descriptors(train, test, segs, W, STEP)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], train[segs.fit.slice])


def test_canonical_scaler_does_not_follow_the_experiment():
    s = dd.canonical_scaler()
    assert (s.scaler_type, s.min_range, s.clip) == ("minmax", 0.02, None)


# ------------------------------------------------------------------ nessuna label
def test_signature_has_no_labels():
    assert list(inspect.signature(dd.machine_descriptors).parameters) == ["train", "test", "segs", "window_size",
                                                                          "step"]


def test_module_imports_neither_loader_nor_manifest():
    tree = ast.parse(Path(dd.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
        elif isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
    assert not {m for m in mods if "loader" in m or "manifest" in m or "label" in m}


# ------------------------------------------------------------------ es e cal senza effetto
def _es_cal_invariant(fn) -> bool:
    train, test = _data(1)
    segs = _segs()
    ref = fn(train, test, segs, W, STEP).as_dict()
    pert = train.copy()
    pert[segs.es.slice] = 50.0                       # valori estremi: cambierebbero min, max e covarianza
    pert[segs.cal.slice] = -50.0
    return fn(pert, test, segs, W, STEP).as_dict() == ref


def test_es_and_cal_do_not_change_anything():
    assert _es_cal_invariant(dd.machine_descriptors)


def test_defect_scaler_fitted_on_the_whole_train_is_detected(monkeypatch):
    monkeypatch.setattr(dd, "fit_segment", lambda train, segs: train)
    assert not _es_cal_invariant(dd.machine_descriptors)


# ------------------------------------------------------------------ il test cambia solo q_out
def test_changing_the_test_changes_only_q_out():
    train, test = _data(2)
    a = _desc(train, test).as_dict()
    pert = test.copy()
    pert[W + 5: W + 25] += 5.0                       # dentro la regione valutata
    b = _desc(train, pert).as_dict()
    changed = {k for k in a if a[k] != b[k]}
    assert changed == {"n_out_cells", "q_out"}


def _edges_invariant() -> bool:
    train, test = _data(3)
    a = _desc(train, test).as_dict()
    pert = test.copy()
    pert[: W - 1] += 9.0                             # primi W−1 punti
    pert[N_TEST - W + 1:] -= 9.0                     # ultimi W−1 punti
    return _desc(train, pert).as_dict() == a


def test_points_outside_the_evaluated_region_do_not_count():
    assert _edges_invariant()


def test_defect_without_mask_is_detected(monkeypatch):
    monkeypatch.setattr(dd, "eval_mask", lambda n, w, step, scenario, mode: np.ones(n, dtype=bool))
    assert not _edges_invariant()


def test_cells_match_the_primary_region_of_the_metrics():
    train, test = _data(4)
    for split in (SPLIT3, LEGACY2):
        segs = _segs(split)
        d = dd.machine_descriptors(train, test, segs, W, STEP)
        assert d.n_test_cells == int(eval_mask(N_TEST, W, STEP, "primary", segs.mode).sum()) * F


# ------------------------------------------------------------------ determinismo
def test_deterministic_bit_for_bit():
    train, test = _data(5)
    a, b = _desc(train, test), _desc(train.copy(), test.copy())
    assert a.as_dict() == b.as_dict()
    assert np.float64(a.d_eff).tobytes() == np.float64(b.d_eff).tobytes()


def test_inputs_are_not_modified():
    train, test = _data(6)
    t0, s0 = train.copy(), test.copy()
    _desc(train, test)
    np.testing.assert_array_equal(train, t0)
    np.testing.assert_array_equal(test, s0)


# ------------------------------------------------------------------ aritmetica di q_out
def _fit_ramp(lo, hi, n_sensors=1):
    """Train con fit = rampa lineare [lo, hi] su ogni sensore; es e cal costanti al centro."""
    segs = _segs()
    train = np.full((N_TRAIN, n_sensors), (lo + hi) / 2, dtype=np.float32)
    train[segs.fit.slice] = np.linspace(lo, hi, len(segs.fit), dtype=np.float32)[:, None]
    return train, segs


def _q_out_single(train, segs, value) -> int:
    """Celle fuori con un solo valore del test diverso dal centro (sensore 0, istante nella regione)."""
    test = np.full((N_TEST, train.shape[1]), float(train[segs.fit.slice][:, 0].mean()), dtype=np.float32)
    test[N_TEST // 2, 0] = value
    return dd.machine_descriptors(train, test, segs, W, STEP).n_out_cells


def test_q_out_bounds_with_full_range():
    train, segs = _fit_ramp(0.0, 1.0)                # d = 1: fuori se x < −0,05 o x > 1,05
    assert _q_out_single(train, segs, 0.0) == 0      # min di fit: dentro
    assert _q_out_single(train, segs, 1.0) == 0      # max di fit: dentro
    assert _q_out_single(train, segs, -0.049) == 0
    assert _q_out_single(train, segs, -0.051) == 1
    assert _q_out_single(train, segs, 1.049) == 0
    assert _q_out_single(train, segs, 1.051) == 1


def test_q_out_denominator_is_floored_at_tau():
    # range 0,01 < τ: d = float32(0,02), u = 0,5, fuori se z > 0,55, cioè x > 0,011 (con τ = 0 sarebbe x > 0,0105)
    train, segs = _fit_ramp(0.0, 0.01)
    assert _q_out_single(train, segs, 0.0108) == 0
    assert _q_out_single(train, segs, 0.0112) == 1
    assert _q_out_single(train, segs, -0.0009) == 0  # sotto: fuori se x < −ε·τ = −0,001
    assert _q_out_single(train, segs, -0.0011) == 1


def test_defect_tau_from_the_experiment_is_detected(monkeypatch):
    monkeypatch.setattr(dd, "DESCRIPTOR_MIN_RANGE", 0.0)
    train, segs = _fit_ramp(0.0, 0.01)
    assert _q_out_single(train, segs, 0.0108) == 1   # con τ = 0 la stessa cella risulterebbe fuori


def test_constant_fit_sensor_uses_tau():
    train, segs = _fit_ramp(0.3, 0.3)                # range nullo: d = τ, banda ±0,001
    assert _q_out_single(train, segs, 0.3009) == 0
    assert _q_out_single(train, segs, 0.3011) == 1


def test_q_out_counts_cells_not_instants():
    train, segs = _fit_ramp(0.0, 1.0, n_sensors=4)
    test = np.full((N_TEST, 4), 0.5, dtype=np.float32)
    rows = np.arange(W + 10, W + 30)                 # 20 istanti, un solo sensore fuori per istante
    test[rows, 2] = 2.0
    d = dd.machine_descriptors(train, test, segs, W, STEP)
    n_region = int(eval_mask(N_TEST, W, STEP, "primary", "split3").sum())
    assert d.n_out_cells == 20 and d.n_test_cells == n_region * 4
    assert d.q_out == 20 / (n_region * 4)
    instants = 20 / n_region                         # difetto: quota di istanti con almeno un sensore fuori
    assert d.q_out != instants


def test_diagnostic_sensor_counts():
    segs = _segs()
    train, _ = _data(7, n_sensors=4)
    train[segs.fit.slice, 0] = 0.4                   # costante
    train[segs.fit.slice, 1] = np.linspace(0.4, 0.41, len(segs.fit))   # range 0,01 < τ
    d = dd.machine_descriptors(train, _data(7, n_sensors=4)[1], segs, W, STEP)
    assert (d.n_sensors, d.n_const_fit_sensors, d.n_floor_sensors) == (4, 1, 2)
    assert d.n_fit_points == len(segs.fit)


# ------------------------------------------------------------------ aritmetica di d_eff
def _reference_pr(z: np.ndarray) -> float:
    lam = np.linalg.eigvalsh(np.cov(z.astype(np.float64), rowvar=False, ddof=1))
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def test_d_eff_matches_eigenvalues_with_38_sensors():
    rng = np.random.default_rng(11)
    mix = rng.standard_normal((38, 38)) * (rng.uniform(size=38) ** 3)
    z = (rng.standard_normal((500, 38)) @ mix).astype(np.float32)
    trace, d_eff, status = dd.participation_ratio(z)
    assert status == dd.D_EFF_DEFINED
    assert d_eff == pytest.approx(_reference_pr(z), abs=1e-12, rel=0)
    assert trace == pytest.approx(float(np.trace(np.cov(z.astype(np.float64), rowvar=False, ddof=1))), rel=1e-12)


def test_frobenius_counts_741_pairs_with_doubled_off_diagonal():
    assert dd.n_pairs(38) == 741
    rng = np.random.default_rng(12)
    z = (rng.standard_normal((400, 38)) @ rng.standard_normal((38, 38))).astype(np.float32)
    C = np.cov(z.astype(np.float64), rowvar=False, ddof=1)
    good = np.trace(C) ** 2 / (C ** 2).sum()
    iu = np.triu_indices(38)
    upper_once = np.trace(C) ** 2 / (C[iu] ** 2).sum()          # difetto: fuori diagonale contata una volta
    _, d_eff, _ = dd.participation_ratio(z)
    assert d_eff == pytest.approx(good, abs=1e-12, rel=0)
    assert abs(d_eff - upper_once) > 1e-3


def test_d_eff_one_variable_sensor_is_exactly_one():
    z = np.zeros((100, 6), dtype=np.float32)
    z[:, 3] = np.linspace(0, 1, 100, dtype=np.float32)
    assert dd.participation_ratio(z)[1:] == (1.0, dd.D_EFF_DEFINED)


def test_d_eff_orthogonal_equal_variances_is_the_number_of_sensors():
    from scipy.linalg import hadamard
    z = ((hadamard(64)[:, 1:39] + 1) / 2).astype(np.float32)   # colonne bilanciate e ortogonali
    _, d_eff, status = dd.participation_ratio(z)
    assert status == dd.D_EFF_DEFINED and d_eff == pytest.approx(38.0, abs=1e-12, rel=0)


def test_d_eff_zero_trace_is_an_explicit_state():
    z = np.zeros((50, 5), dtype=np.float32)
    assert dd.participation_ratio(z) == (0.0, None, dd.D_EFF_UNDEFINED)


def test_all_constant_fit_gives_undefined_d_eff_end_to_end():
    segs = _segs()
    train, test = _data(8)
    train[segs.fit.slice] = np.float32(0.1)          # costante non rappresentabile esattamente: scalato vale 0,0
    d = dd.machine_descriptors(train, test, segs, W, STEP)
    assert (d.trace_cov, d.d_eff, d.d_eff_status) == (0.0, None, dd.D_EFF_UNDEFINED)
    assert d.n_const_fit_sensors == F


def test_constant_sensor_contributes_zero():
    rng = np.random.default_rng(13)
    z = rng.uniform(size=(200, 4)).astype(np.float32)
    z0 = np.concatenate([z, np.zeros((200, 1), dtype=np.float32)], axis=1)
    a, b = dd.participation_ratio(z), dd.participation_ratio(z0)
    assert a == b


def test_d_eff_uses_the_canonical_scaled_fit_points():
    train, test = _data(9)
    segs = _segs()
    d = dd.machine_descriptors(train, test, segs, W, STEP)
    z = dd.canonical_scaler().fit_transform(train[segs.fit.slice])
    assert d.d_eff == pytest.approx(_reference_pr(z), abs=1e-12, rel=0)


def test_legacy2_uses_the_historical_cut():
    train, test = _data(10)
    segs = _segs(LEGACY2)
    d = dd.machine_descriptors(train, test, segs, W, STEP)
    assert d.n_fit_points == len(segs.fit) == 240
    z = dd.canonical_scaler().fit_transform(train[segs.fit.slice])
    assert d.d_eff == pytest.approx(_reference_pr(z), abs=1e-12, rel=0)


def test_wrong_shapes_are_refused():
    train, test = _data(11)
    with pytest.raises(ValueError):
        dd.machine_descriptors(train[:, :3], test, _segs(), W, STEP)
    with pytest.raises(ValueError):
        dd.machine_descriptors(train[:-1], test, _segs(), W, STEP)


# ------------------------------------------------------------------ schema della tabella machines (nota su D-72)
import pandas as pd  # noqa: E402

from src.pipeline import table_schema as ts  # noqa: E402


def _row(**over):
    r = {"analysis_id": "a" * 12, "dataset": "synth", "machine": "m-1", "group": "1", "machine_role": "eval",
         "split_mode": "split3", "n_sensors": 38, "n_fit_points": 1000, "n_test_cells": 3800, "n_out_cells": 38,
         "q_out": 0.01, "n_const_fit_sensors": 2, "n_floor_sensors": 5, "trace_cov": 1.5, "d_eff": 4.2,
         "d_eff_status": "defined"}
    r.update(over)
    return r


def _frame(*rows):
    df = pd.DataFrame(list(rows))
    df["d_eff"] = df["d_eff"].astype("float64")
    return df


def test_machines_schema_columns_and_key():
    assert ts.columns("machines") == ("analysis_id", "dataset", "machine", "group", "machine_role", "split_mode",
                                      "n_sensors", "n_fit_points", "n_test_cells", "n_out_cells", "q_out",
                                      "n_const_fit_sensors", "n_floor_sensors", "trace_cov", "d_eff",
                                      "d_eff_status")
    assert ts.PRIMARY_KEYS["machines"] == ("analysis_id", "machine")
    assert "preproc" not in ts.columns("machines")
    assert ts.D_EFF_STATUSES == dd.D_EFF_STATUSES


def test_machines_schema_accepts_valid_rows_and_round_trips(tmp_path):
    df = _frame(_row(), _row(machine="m-2", trace_cov=0.0, d_eff=None, d_eff_status="undefined_zero_trace",
                             n_const_fit_sensors=38, n_floor_sensors=38))
    out = ts.validate(df, "machines")
    p = tmp_path / "machines.csv.gz"
    p.write_bytes(ts.to_csv_gz_bytes(df, "machines"))
    back = ts.read_csv_gz(p, "machines")
    pd.testing.assert_frame_equal(back, out)
    assert back["d_eff"].isna().tolist() == [False, True]


@pytest.mark.parametrize("over, msg", [
    ({"d_eff": None}, "d_eff"),                                             # nullo con stato defined
    ({"d_eff_status": "undefined_zero_trace"}, "d_eff"),                   # valore con stato non definito
    ({"d_eff_status": "boh"}, "d_eff_status"),
    ({"d_eff": 0.5}, "d_eff"),                                              # sotto 1
    ({"d_eff": 38.001}, "d_eff"),                                           # sopra n_sensors
    ({"q_out": 0.02}, "q_out"),                                             # diverso da out/cells
    ({"n_out_cells": 4000, "q_out": 4000 / 3800}, "n_out_cells"),
    ({"n_test_cells": 0, "n_out_cells": 0, "q_out": 0.0}, "n_test_cells"),
    ({"n_const_fit_sensors": 6}, "n_const_fit_sensors"),                   # costanti > floor
    ({"n_floor_sensors": 39, "n_const_fit_sensors": 2}, "n_floor_sensors"),
    ({"trace_cov": -1.0}, "trace_cov"),
    ({"trace_cov": 0.0}, "trace_cov"),                                      # tr C = 0 con stato defined
    ({"split_mode": "boh"}, "split_mode"),
    ({"n_fit_points": 0}, "n_fit_points"),
])
def test_machines_schema_rejects(over, msg):
    with pytest.raises(ts.TableSchemaError, match=msg):
        ts.validate(_frame(_row(**over)), "machines")


def test_machines_schema_bounds_tolerance_is_relative_1e_12():
    ts.validate(_frame(_row(d_eff=38.0 * (1 + 5e-13))), "machines")
    ts.validate(_frame(_row(d_eff=1.0 - 5e-13)), "machines")
    with pytest.raises(ts.TableSchemaError):
        ts.validate(_frame(_row(d_eff=38.0 * (1 + 1e-11))), "machines")


def test_machines_schema_rejects_duplicate_machine():
    with pytest.raises(ts.TableSchemaError, match="chiave primaria"):
        ts.validate(_frame(_row(), _row()), "machines")


def test_descriptor_output_fits_the_schema():
    train, test = _data(14)
    d = _desc(train, test).as_dict()
    row = dict(analysis_id="b" * 12, dataset="synth", machine="m-1", group="1", machine_role="dev",
               split_mode="split3", **d)
    ts.validate(_frame(row), "machines")
