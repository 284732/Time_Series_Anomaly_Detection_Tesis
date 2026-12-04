"""
D-26: quanto della normalizzazione originale di SMD (min-max per sensore su train + test) sopravvive allo scaler
canonico (minmax fittato su fit, pavimento ``min_range`` = τ = 0,02; D-40, D-65).

Ipotesi: per ogni sensore non costante il dato distribuito è x' = a·x + b con a > 0, dove a e b dipendono dagli estremi
di train + test. Lo scaler minmax su fit dà z = (x' − min_fit x') / max(max_fit x' − min_fit x', τ), quindi:
  * ampiezza su fit (in unità x') ≥ τ: z = (x − min_fit x) / (max_fit x − min_fit x), indipendente da a e b;
  * ampiezza su fit in (0; τ): z = a·(x − min_fit x) / τ, dipende da a (cioè dagli estremi del test);
  * ampiezza nulla su fit, variabile fuori: z = a·(x − min_fit x) / τ (con τ = 0: scala 1, z = a·(x − min_fit x));
  * costante ovunque: z = 0.

Dati sintetici (D-16), ``SMDScaler`` del progetto senza modifiche. Due varianti del dataset distribuito differiscono
solo per un picco nel test, che sposta il massimo su train + test e quindi (a, b); si confrontano le uscite dello
scaler su tutti gli istanti tranne il picco.

Tolleranza (aritmetica float32): x' è calcolato in float32 (errore ≤ pochi u per valore, x' ∈ [0, 1], u = 2⁻²⁴);
lo scaler prende min e max per selezione (esatti), calcola l'ampiezza w' in float32 (un arrotondamento), trasforma in
float64 e riconverte in float32 (u·|z|). Ne segue |Δz| ≲ c·u·(1 + |z|)/w'; si usa c = 8 con w' = la minima ampiezza
su fit tra i due casi confrontati. Il confronto con il riferimento in unità grezze usa la stessa forma con
max|x|/w_x.

Prove di difetto: i casi che devono cambiare cambiano di molti ordini di grandezza oltre la tolleranza; una
trasformazione crescente ma non affine e una affine decrescente rompono l'invarianza e il test lo rileva.
"""

import numpy as np
import pytest

from src.preprocessing.scaler import SMDScaler

TAU = 0.02
U32 = 2.0 ** -24
C_TOL = 8.0
T, T_FIT, T_TRAIN = 1000, 360, 600          # train = [0, 600), fit = primo 60% del train, test = [600, 1000)
SPIKE = 900                                  # istante del picco (nel test), escluso dai confronti

NORMAL, SMALL, ZERO_FIT, CONST = 0, 1, 2, 3


def raw_series(spike: float = None) -> np.ndarray:
    """Serie grezza (unità «fisiche») train + test, float32. ``spike``: valore del picco nelle colonne 0-2."""
    rng = np.random.default_rng(7)
    x = np.empty((T, 4), dtype=np.float64)
    x[:, NORMAL] = rng.uniform(0.0, 10.0, T)
    x[T_TRAIN + 50:T_TRAIN + 60, NORMAL] = 14.0                     # anomalia nel test
    x[:T_TRAIN, SMALL] = rng.uniform(5.0, 5.1, T_TRAIN)             # ampiezza grezza su fit ≈ 0,1
    x[T_TRAIN:, SMALL] = rng.uniform(0.0, 10.0, T - T_TRAIN)
    x[:T_TRAIN, ZERO_FIT] = 3.0                                     # costante su train
    x[T_TRAIN:, ZERO_FIT] = rng.uniform(0.0, 10.0, T - T_TRAIN)
    x[:, CONST] = 4.0
    if spike is not None:
        x[SPIKE, :CONST] = spike
    return x.astype(np.float32)


def distribute(x: np.ndarray, const_value: float = 0.0) -> np.ndarray:
    """Normalizzazione «distribuita» (D-26): min-max per sensore su train + test, in float32.
    Sensori costanti: valore ``const_value`` (la procedura originale non è documentata)."""
    lo, hi = x.min(axis=0), x.max(axis=0)
    rng_ = hi - lo
    out = np.where(rng_ > 0, (x - lo) / np.where(rng_ > 0, rng_, 1), np.float32(const_value))
    return out.astype(np.float32)


def scale(xd: np.ndarray, tau: float = TAU):
    sc = SMDScaler("minmax", clip=None, min_range=tau).fit(xd[:T_FIT])
    return sc.transform(xd), sc


def fit_width(xd: np.ndarray) -> np.ndarray:
    return xd[:T_FIT].max(axis=0).astype(np.float64) - xd[:T_FIT].min(axis=0)


KEEP = np.ones(T, dtype=bool)
KEEP[SPIKE] = False


def tol(z: np.ndarray, width: float, amp: float = 1.0) -> np.ndarray:
    """Tolleranza per elemento: c·u·(1 + |z|)·amp/width (amp = max|valore| nelle unità in cui si misura width)."""
    return C_TOL * U32 * (1.0 + np.abs(z.astype(np.float64))) * amp / width


@pytest.fixture(scope="module")
def two_versions():
    """Due versioni distribuite dello stesso dato grezzo: senza picco (A) e con picco nel test (B)."""
    xa, xb = raw_series(), raw_series(spike=30.0)
    da, db = distribute(xa, 0.0), distribute(xb, 0.7)
    return xa, da, db


# ---------------------------------------------------------------- premesse dello scenario
def test_scenario_premises(two_versions):
    _, da, db = two_versions
    wa, wb = fit_width(da), fit_width(db)
    assert wa[NORMAL] >= TAU and wb[NORMAL] >= TAU
    assert 0 < wa[SMALL] < TAU and 0 < wb[SMALL] < TAU
    assert wa[ZERO_FIT] == 0 and wb[ZERO_FIT] == 0
    assert np.ptp(da[T_TRAIN:, ZERO_FIT]) > 0
    # (a, b) diversi tra A e B nelle colonne 0-2: il picco ha spostato il massimo su train + test
    assert not np.allclose(da[KEEP, :CONST], db[KEEP, :CONST], atol=1e-3)
    assert da[:, CONST].tolist() != db[:, CONST].tolist()


# ---------------------------------------------------------------- τ = 0,02 (protocollo canonico)
def test_wide_sensor_invariant_to_affine_normalization(two_versions):
    xa, da, db = two_versions
    za, _ = scale(da)
    zb, _ = scale(db)
    w = min(fit_width(da)[NORMAL], fit_width(db)[NORMAL])
    a, b = za[KEEP, NORMAL], zb[KEEP, NORMAL]
    assert np.all(np.abs(a.astype(np.float64) - b) <= tol(a, w))
    # e coincide con il minmax su fit dei dati grezzi, senza pavimento: nessuna traccia di (a, b)
    zr, _ = scale(xa, tau=0.0)
    wx = fit_width(xa)[NORMAL]
    amp = float(np.abs(xa[:, NORMAL]).max())
    r = zr[:, NORMAL]
    assert np.all(np.abs(za[:, NORMAL].astype(np.float64) - r) <= tol(r, wx, amp) + tol(za[:, NORMAL], fit_width(da)[NORMAL]))


def test_small_range_sensor_depends_on_test_extremes(two_versions):
    _, da, db = two_versions
    za, _ = scale(da)
    zb, _ = scale(db)
    a, b = za[KEEP, SMALL].astype(np.float64), zb[KEEP, SMALL].astype(np.float64)
    diff = np.abs(a - b).max()
    assert diff > 1e3 * tol(a, TAU).max()
    # forma attesa: z = (x' − min_fit x') / float32(τ), proporzionale ad a
    xa_ = da[:, SMALL].astype(np.float64)
    expect = (xa_ - da[:T_FIT, SMALL].min()) / float(np.float32(TAU))
    assert np.allclose(za[:, SMALL], expect, rtol=1e-5, atol=1e-5)


def test_zero_fit_range_sensor_depends_on_test_extremes(two_versions):
    _, da, db = two_versions
    za, _ = scale(da)
    zb, _ = scale(db)
    a, b = za[KEEP, ZERO_FIT].astype(np.float64), zb[KEEP, ZERO_FIT].astype(np.float64)
    assert np.all(a[:T_TRAIN] == 0) and np.all(b[:T_TRAIN] == 0)
    assert np.abs(a - b).max() > 1e3 * tol(a, TAU).max()


def test_constant_sensor_is_zero_in_both(two_versions):
    _, da, db = two_versions
    for tau in (TAU, 0.0):
        za, _ = scale(da, tau)
        zb, _ = scale(db, tau)
        assert np.all(za[:, CONST] == 0.0) and np.all(zb[:, CONST] == 0.0)


# ---------------------------------------------------------------- τ = 0 (livello official_tau0)
def test_tau0_only_zero_fit_range_stays_dependent(two_versions):
    _, da, db = two_versions
    za, _ = scale(da, 0.0)
    zb, _ = scale(db, 0.0)
    for col in (NORMAL, SMALL):
        w = min(fit_width(da)[col], fit_width(db)[col])
        a, b = za[KEEP, col], zb[KEEP, col]
        assert np.all(np.abs(a.astype(np.float64) - b) <= tol(a, w)), col
    a, b = za[KEEP, ZERO_FIT].astype(np.float64), zb[KEEP, ZERO_FIT].astype(np.float64)
    assert np.abs(a - b).max() > 1e3 * tol(a, 1.0).max()     # scala 1: z = x' − min_fit x' = a·(x − 3)


# ---------------------------------------------------------------- prove di difetto
def test_non_affine_monotone_map_breaks_invariance(two_versions):
    """Una trasformazione crescente ma non affine (x'²) non è annullata: il test se ne accorge."""
    _, da, _ = two_versions
    za, _ = scale(da)
    zq, _ = scale(np.square(da))
    w = min(fit_width(da)[NORMAL], fit_width(np.square(da))[NORMAL])
    assert np.abs(za[:, NORMAL].astype(np.float64) - zq[:, NORMAL]).max() > 1e3 * tol(za[:, NORMAL], w).max()


def test_decreasing_affine_map_breaks_invariance(two_versions):
    """a < 0 non rientra nell'argomento: z diventa 1 − z sul fit."""
    _, da, _ = two_versions
    za, _ = scale(da)
    zn, _ = scale((1.0 - da).astype(np.float32))
    assert np.abs(za[:, NORMAL].astype(np.float64) - zn[:, NORMAL]).max() > 0.5
    assert np.allclose(zn[:T_FIT, NORMAL], 1.0 - za[:T_FIT, NORMAL], atol=1e-5)
