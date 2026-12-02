"""
F10 passo 2: VUS-PR nella tabella ``free`` (D-34, note del 2026-12-02).

Oracolo: ``tests/fixtures/vus_pr_reference.json``, 17 casi solo sintetici calcolati una volta con l'implementazione
ufficiale di TSB-AD (commit ``303dffb…``, ``get_metrics(..., slidingWindow=100, version='opt', thre=250)``)
nell'ambiente separato (``scripts/vus_reference/make_vus_fixtures.py``). Tolleranza approvata (D-17, nota su D-34): atol = 1e-12,
rtol = 0, su VUS-PR e su ognuna delle 101 AP per buffer.

Verifiche: valori delle fixture; provenance e parametri coerenti con le costanti del codice; invarianza di scala (bit a
bit); score costante contro una formula indipendente; TPR monotona e finale = 1 (per questo punto finale e incrementi
negativi non hanno effetto); ``free_metrics`` e righe della tabella (``diagnostic`` falso, regione senza le due classi
con il suo ``nan_reason``); prove di difetto (soglia ``>``, buffer ⌊w/2⌋ + 1, precisione del punto precedente).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics as mt
from src.pipeline import analysis_grid as ag
from src.pipeline import table_schema as ts
from tests.test_f6_rows import LEG, _identity, _plan, _residuals

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "vus_pr_reference.json"
ATOL = 1e-12
REF_COMMIT = "303dffbfc11612995b17b06633f8c9d0ea0e38e5"


@pytest.fixture(scope="module")
def ref():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _labels(case):
    y = np.zeros(case["n"], dtype=int)
    for a, b in case["events"]:
        y[a:b + 1] = 1
    return y


def _case(ref, name):
    return next(c for c in ref["cases"] if c["name"] == name)


def _deviations(ref, fn=None):
    """{caso: (scarto su VUS-PR, scarto massimo sulle AP per buffer)}."""
    fn = fn or mt.vus_pr_curve
    out = {}
    for c in ref["cases"]:
        v, ap = fn(_labels(c), np.array(c["score"], dtype=np.float64))
        out[c["name"]] = (abs(v - c["vus_pr"]), max(abs(a - b) for a, b in zip(ap, c["ap_per_window"])))
    return out


# ---------------------------------------------------------------- riferimento
def test_fixture_provenance_matches_the_code_constants(ref):
    assert ref["metric"] == "VUS-PR" and ref["reference"]["commit"] == REF_COMMIT
    assert ref["parameters"] == {"slidingWindow": mt.VUS_SLIDING_WINDOW, "thre": mt.VUS_THRE, "version": "opt"}
    assert (mt.VUS_SLIDING_WINDOW, mt.VUS_THRE) == (100, 250)                     # D-34
    assert len(ref["cases"]) == 17
    assert all(c["opt_mem_identical"] for c in ref["cases"])


def test_matches_the_reference_on_all_cases(ref):
    dev = _deviations(ref)
    bad = {k: v for k, v in dev.items() if v[0] > ATOL or v[1] > ATOL}
    assert not bad, f"oltre atol = {ATOL}: {bad}"


def test_one_ap_per_buffer_length(ref):
    c = _case(ref, "multi_events")
    v, ap = mt.vus_pr_curve(_labels(c), np.array(c["score"]))
    assert len(ap) == mt.VUS_SLIDING_WINDOW + 1 and v == sum(ap) / len(ap)


# ---------------------------------------------------------------- proprietà
def test_scale_invariance_is_exact(ref):
    c = _case(ref, "multi_events")
    y, s = _labels(c), np.array(c["score"], dtype=np.float64)
    base = mt.vus_pr_curve(y, s)
    for f in (1e-8, 1e8):
        assert mt.vus_pr_curve(y, s * f) == base


def _independent_buffer_sum(y, w):
    """Somma dei pesi di buffer dalla definizione, ciclo esplicito punto per punto (indipendente dal codice)."""
    n, h = len(y), w // 2
    lab = y.astype(float)
    starts = [t for t in range(n) if y[t] == 1 and (t == 0 or y[t - 1] == 0)]
    ends = [t for t in range(n) if y[t] == 1 and (t == n - 1 or y[t + 1] == 0)]
    for s0, e0 in zip(starts, ends):
        for d in range(1, h + 1):
            if e0 + d < n:
                lab[e0 + d] += np.sqrt(1 - d / w)
            if s0 - d >= 0:
                lab[s0 - d] += np.sqrt(1 - d / w)
    lab = np.minimum(1.0, lab)
    return float(lab[y == 0].sum())


def test_constant_score_matches_the_closed_form(ref):
    """Score costante: ogni soglia predice tutti i punti, quindi AP_w = TPR_1 · Prec_1 = (P + B_w)/n."""
    c = _case(ref, "constant_score")
    y = _labels(c)
    _, ap = mt.vus_pr_curve(y, np.full(c["n"], 0.5))
    expected = [(y.sum() + _independent_buffer_sum(y, w)) / c["n"] for w in range(mt.VUS_SLIDING_WINDOW + 1)]
    assert max(abs(a - b) for a, b in zip(ap, expected)) <= ATOL


# ---------------------------------------------------------------- integrazione nella tabella free
def test_free_metrics_contains_vus_pr_on_the_evaluated_region(ref):
    c = _case(ref, "cut_by_region")
    y, s = _labels(c), np.array(c["score"], dtype=np.float64)
    pad = 37
    y_full = np.concatenate((np.zeros(pad, int), y, np.zeros(pad, int)))
    s_full = np.concatenate((np.full(pad, 99.0), s, np.full(pad, 99.0)))
    mask = np.zeros(len(y_full), dtype=bool)
    mask[pad:pad + len(y)] = True
    out = mt.free_metrics(y_full, s_full, mask)
    assert "vus_pr" in ts.FREE_METRICS and out["vus_pr"] == mt.vus_pr_curve(y, s)[0]
    assert abs(out["vus_pr"] - c["vus_pr"]) <= ATOL


def _rows(labels):
    plan = _plan()
    rng = np.random.default_rng(0)
    fs = ag.fit_scores(_residuals(rng, LEG), plan, native_only=False, top_k=None, geom=LEG)
    return pd.DataFrame(ag.metric_rows(_identity(), fs, labels, LEG, plan).free)


def test_vus_pr_row_is_not_diagnostic():
    from tests.test_f6_rows import LABELS
    free = _rows(LABELS)
    v = free[free["metric"] == "vus_pr"]
    assert len(v) == 2 and not v["diagnostic"].any() and v["value"].notna().all()     # una per ts_agg


def test_region_without_both_classes_gives_a_nan_row_with_its_reason():
    free = _rows(np.zeros(120, dtype=int))
    v = free[free["metric"] == "vus_pr"]
    assert len(v) == 2 and v["value"].isna().all()
    assert (v["nan_reason"] == "region_without_both_classes").all()


def test_tpr_is_non_decreasing_and_ends_at_one(ref, monkeypatch):
    """Fatto della definizione: E_j, B_j ed existence_j non decrescono con j e (E + B)/(P + B/2) non decresce in E e
    in B (E ≤ P), quindi TPR è monotona; all'ultima soglia tutti i punti sono predetti, TP ≥ P_new e tutti i segmenti
    sono toccati, quindi TPR finale = 1. Per questo «punto finale escluso» e «incrementi negativi non troncati» non
    cambiano mai il valore: le due mutazioni corrispondenti sono equivalenti e non si possono rilevare."""
    seen = []
    original = mt._vus_ap

    def probe(tpr, prec):
        seen.append(np.array(tpr))
        return original(tpr, prec)
    monkeypatch.setattr(mt, "_vus_ap", probe)
    _deviations(ref)
    assert len(seen) == len(ref["cases"]) * (mt.VUS_SLIDING_WINDOW + 1)
    assert all((np.diff(t) >= 0).all() and t[-1] == 1.0 for t in seen)


# ---------------------------------------------------------------- prove di difetto
def _strict(neg_tau, values):
    return np.searchsorted(neg_tau, -values, side="right")          # allarme se s > τ (invece di s ≥ τ)


def _wide(w):
    return w // 2 + 1                                                # buffer ⌊w/2⌋ + 1


def _previous_precision(tpr, prec):
    return float(np.dot(np.diff(np.concatenate(([0.0], tpr))), np.concatenate(([1.0], prec[:-1]))))


@pytest.mark.parametrize("name, attr, mutant", [
    ("soglia >", "_vus_first_threshold", _strict),
    ("buffer w//2 + 1", "_vus_buffer_half", _wide),
    ("precisione del punto precedente", "_vus_ap", _previous_precision),
])
def test_defects_are_detected(ref, monkeypatch, name, attr, mutant):
    monkeypatch.setattr(mt, attr, mutant)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = _deviations(ref)
    worst = max(max(v) if np.isfinite(max(v)) else np.inf for v in dev.values())
    assert worst > ATOL, f"difetto non rilevato: {name}"
