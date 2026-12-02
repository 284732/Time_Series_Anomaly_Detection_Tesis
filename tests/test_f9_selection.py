"""
F9 passo 4: selezione delle configurazioni di tuning (``src/tuning/selection.py``, ``scripts/f9_select.py``; D-41,
D-39, D-69, D-74; note del 2026-11-30).

Tabelle sintetiche in memoria su una griglia ridotta ricavata da ``configs/tuning/grid.yaml`` (K = 2) e sul piano di
tuning vero; ogni regola ha una prova di difetto (la variante sbagliata darebbe un'altra scelta o nessun errore).
Il test end-to-end (``slow``) fa fit e analisi sintetici in ``tmp_path`` e prova i rifiuti sugli ingressi. Nessun
dato reale, nessuno store reale.
"""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.pipeline import analysis_grid as ag
from src.tuning import grid as tg
from src.tuning import selection as sel
from src.utils import schema
from src.utils.analysis_plan import load_analysis_plan
from src.utils.config import load_yaml_strict

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "configs" / "tuning" / "grid.yaml"
PLAN = ROOT / "configs" / "analysis" / "tuning.yaml"
MACHINES = ("m-a", "m-b")
SEEDS = (42, 43, 44)
FAMS = ("pca", "conv_autoencoder", "lstm_forecaster", "rolling_zscore")


def small_grid_raw(k=2, families=FAMS):
    raw = load_yaml_strict(GRID)
    raw["k"], raw["k_reduced"] = k, k - 1
    raw["families"] = {f: {**raw["families"][f], "points": raw["families"][f]["points"][:k]} for f in families}
    raw["pilot"]["families"] = [f for f in families if schema.MODEL_SCHEMAS[f].trained]
    bf = raw["tie_break"]["complexity"]["by_family"]
    raw["tie_break"]["complexity"]["by_family"] = {f: c for f, c in bf.items() if f in families}
    return raw


@pytest.fixture(scope="module")
def grid():
    return tg.validate_grid(small_grid_raw())


@pytest.fixture(scope="module")
def plan():
    return load_analysis_plan(PLAN)


def _det(model):
    return bool(schema.model_class(model).deterministic)


def default_value(model, slot, combo, machine, seed, plan_combos):
    """Valori distinti senza parità: vince lo slot più alto e l'ultima combinazione."""
    return 0.3 + 0.01 * slot + 0.0001 * plan_combos.index(combo)


def make_slot(grid, plan, slot, value=default_value, failed=(), extra_free=(), drop_free=(), det_fits=1,
              epochs=None, n_components=None):
    """SlotData sintetico. ``failed``: (model, machine, seed) con fit failed; ``extra_free``: righe in più (dict);
    ``drop_free``: (model, machine, seed, combo) tolte; ``epochs``: {(model, machine, seed): (best, stop)}."""
    free, fits, absent = [], [], {}
    for model in grid.models_of_slot(slot):
        det = _det(model)
        seeds = SEEDS[:det_fits] if det else SEEDS
        combos = tg.scoring_combos(plan, model)
        n_complete = 0
        for machine in MACHINES:
            for seed in seeds:
                key = f"{model}-{slot}-{machine}-{seed}"
                st = "failed" if (model, machine, seed) in failed else "complete"
                trained = schema.MODEL_SCHEMAS[model].trained
                be, se = (epochs or {}).get((model, machine, seed), (50, 60) if trained else (None, None))
                nc = None
                if model in tg.FLOAT_ONLY:
                    nc = (n_components or {}).get((slot, machine), 3 + slot)
                fits.append({"fit_key": key, "model": model, "config_id": f"cid-{model}-{slot}", "machine": machine,
                             "seed": seed, "deterministic": det, "status": st,
                             "best_epoch": be if st == "complete" else None,
                             "stopped_epoch": se if st == "complete" else None,
                             "n_components": nc if st == "complete" else None})
                if st != "complete":
                    continue
                n_complete += 1
                for c in combos:
                    if (model, machine, seed, c) in drop_free:
                        continue
                    v = value(model, slot, c, machine, seed, combos)
                    base = {"model": model, "fit_key": key, "machine": machine, "seed": seed, "diagnostic": False,
                            "scenario": "primary", "ts_agg": "last", "window_time_agg": c[0], "sensor_agg": c[1],
                            "normalizer": c[2]}
                    free.append({**base, "metric": "ap_norm", "value": v,
                                 "nan_reason": "region_without_both_classes" if np.isnan(v) else None})
                    free.append({**base, "metric": "ap", "value": 0.99, "nan_reason": None})   # altra metrica
        exp = sel._absent_expected(plan, model, n_complete)
        if exp:
            absent[model] = exp
    for r in extra_free:
        free.append(r)
    return sel.SlotData(slot=slot, experiment=f"tuning_slot_{slot}", analysis_id=f"{slot:012d}",
                        config_sha256="c" * 64, machines=MACHINES, seeds=SEEDS, max_epochs=100, patience=10,
                        batch_size=64, free=pd.DataFrame(free), fits=pd.DataFrame(fits), absent_rows=absent,
                        git={"commit": "abc", "dirty": False})


def run(grid, plan, slots):
    combos = sel.combo_table(slots, grid, plan)
    return combos, sel.select(combos, grid)


def slots_of(grid, plan, **kw):
    per = kw.pop("per_slot", {})
    return {s: make_slot(grid, plan, s, **{**kw, **per.get(s, {})}) for s in grid.slots()}


# ------------------------------------------------------------------ base
def test_happy_path_and_criterion_by_hand(grid, plan):
    combos, chosen = run(grid, plan, slots_of(grid, plan))
    for f in FAMS:
        b = chosen[f]["best"]
        assert b["slot"] == 2 and b["selectable"]
        last = tg.scoring_combos(plan, f)[-1]
        assert (b["window_time_agg"], b["sensor_agg"], b["normalizer"]) == last
        assert b["criterion"] == pytest.approx(0.32 + 0.0001 * (len(tg.scoring_combos(plan, f)) - 1))
    assert chosen["input_norm"]["best"]["slot"] == 1                      # K = 1
    n = combos.groupby("family").size().to_dict()
    assert n == {"pca": 28, "conv_autoencoder": 28, "lstm_forecaster": 14, "rolling_zscore": 2, "input_norm": 14}


def test_criterion_is_mean_over_seeds_then_machines_without_skipna(grid, plan):
    vals = {("m-a", 42): 0.1, ("m-a", 43): 0.2, ("m-a", 44): 0.6, ("m-b", 42): 0.4, ("m-b", 43): 0.4, ("m-b", 44): 0.4}
    f = lambda m, s, c, mc, sd, cs: vals[(mc, sd)] if m == "conv_autoencoder" else default_value(m, s, c, mc, sd, cs)
    combos, _ = run(grid, plan, slots_of(grid, plan, value=f))
    r = combos[(combos["family"] == "conv_autoencoder")].iloc[0]
    assert r["criterion"] == pytest.approx((0.3 + 0.4) / 2)
    assert json.loads(r["per_machine"]) == pytest.approx({"m-a": 0.3, "m-b": 0.4})


# ------------------------------------------------------------------ deterministici (nota del 2026-11-30)
def test_deterministic_models_use_the_single_fit_per_machine(grid, plan, monkeypatch):
    f = lambda m, s, c, mc, sd, cs: (0.5 if mc == "m-a" else 0.7) if m == "pca" else default_value(m, s, c, mc, sd, cs)
    slots = slots_of(grid, plan, value=f)
    combos, _ = run(grid, plan, slots)
    r = combos[combos["family"] == "pca"]
    assert (r["n_fits"] == 2).all() and np.allclose(r["criterion"], 0.6) and r["selectable"].all()
    # difetto: aspettarsi un fit per seed anche per i deterministici → errore su dati corretti
    monkeypatch.setattr(sel, "expected_fits_per_machine", lambda det, n: n)
    with pytest.raises(sel.SelectionError, match="fit per macchina"):
        sel.combo_table(slots, grid, plan)


def test_deterministic_with_more_fits_per_machine_is_an_error(grid, plan):
    with pytest.raises(sel.SelectionError, match="fit per macchina"):
        sel.combo_table(slots_of(grid, plan, det_fits=2), grid, plan)


def test_deterministic_nan_on_one_machine_fit_blocks_the_combination(grid, plan):
    def f(m, s, c, mc, sd, cs):
        if m == "pca" and s == 2 and c == cs[-1] and mc == "m-b":
            return float("nan")
        return default_value(m, s, c, mc, sd, cs)
    combos, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    r = combos[(combos["family"] == "pca") & (combos["slot"] == 2)]
    assert int((~r["selectable"]).sum()) == 1 and r.loc[~r["selectable"], "n_nan"].iloc[0] == 1
    b = chosen["pca"]["best"]
    assert (b["slot"], b["window_time_agg"], b["sensor_agg"], b["normalizer"]) == (2, *tg.scoring_combos(plan, "pca")[-2])


# ------------------------------------------------------------------ NaN e fit falliti
def test_nan_makes_the_combination_unselectable_no_skipna(grid, plan):
    def f(m, s, c, mc, sd, cs):
        if m == "lstm_forecaster" and s == 1 and c == cs[0]:
            return float("nan") if (mc, sd) == ("m-a", 43) else 0.9
        return default_value(m, s, c, mc, sd, cs)
    slots = slots_of(grid, plan, value=f)
    combos, chosen = run(grid, plan, slots)
    b = chosen["lstm_forecaster"]["best"]
    assert b["slot"] == 2
    r = combos[(combos["family"] == "lstm_forecaster") & (combos["slot"] == 1)].iloc[0]
    assert not r["selectable"] and r["reason"] == sel.REASON_NAN and np.isnan(r["criterion"])
    assert json.loads(r["nan_reasons"]) == {"region_without_both_classes": 1}
    # difetto: con skipna (default di pandas) la combinazione con NaN vincerebbe
    c0 = tg.scoring_combos(plan, "lstm_forecaster")[0]
    fr = slots[1].free
    fr = fr[(fr.model == "lstm_forecaster") & (fr.metric == "ap_norm") & (fr.window_time_agg == c0[0])
            & (fr.sensor_agg == c0[1]) & (fr.normalizer == c0[2])]
    naive = fr.groupby("machine")["value"].mean().mean()
    assert naive > b["criterion"]


def test_failed_fit_makes_the_whole_point_unselectable(grid, plan):
    f = lambda m, s, c, mc, sd, cs: 0.95 if (m == "conv_autoencoder" and s == 1) else default_value(m, s, c, mc, sd, cs)
    slots = slots_of(grid, plan, value=f, per_slot={1: {"failed": {("conv_autoencoder", "m-b", 44)}}})
    combos, chosen = run(grid, plan, slots)
    r = combos[(combos["family"] == "conv_autoencoder") & (combos["slot"] == 1)]
    assert len(r) == 14 and not r["selectable"].any() and set(r["reason"]) == {sel.REASON_FAILED}
    assert (r["n_failed_fits"] == 1).all()
    assert chosen["conv_autoencoder"]["best"]["slot"] == 2
    # difetto: ignorare il fit failed (righe dei fit complete) sceglierebbe lo slot 1
    fr = slots[1].free
    assert fr[(fr.model == "conv_autoencoder") & (fr.metric == "ap_norm")]["value"].mean() > \
        chosen["conv_autoencoder"]["best"]["criterion"]


def test_family_without_selectable_combinations_stops(grid, plan):
    slots = slots_of(grid, plan, failed={("rolling_zscore", "m-a", 42)})
    combos = sel.combo_table(slots, grid, plan)
    with pytest.raises(sel.SelectionError, match="rolling_zscore: nessuna combinazione selezionabile"):
        sel.select(combos, grid)


# ------------------------------------------------------------------ righe lette, assenti, mancanti
@pytest.mark.parametrize("override", [{"ts_agg": "mean"}, {"scenario": "test_context"}, {"diagnostic": True},
                                      {"metric": "roc_auc"}, {"model": "random_baseline"}])
def test_rows_outside_the_criterion_are_not_read(grid, plan, override):
    c = tg.scoring_combos(plan, "pca")[0]
    extra = [{"model": "pca", "fit_key": f"pca-1-{m}-42", "machine": m, "seed": 42, "diagnostic": False,
              "scenario": "primary", "ts_agg": "last", "window_time_agg": c[0], "sensor_agg": c[1],
              "normalizer": c[2], "metric": "ap_norm", "value": 1.0, "nan_reason": None, **override}
             for m in MACHINES]
    slots = slots_of(grid, plan, per_slot={1: {"extra_free": extra}})
    _, chosen = run(grid, plan, slots)
    assert chosen["pca"]["best"]["slot"] == 2
    # difetto: senza il filtro le righe (valore 1.0) entrerebbero nel criterio
    fr = slots[1].free
    assert fr[(fr.model.isin(["pca", "random_baseline"])) & (fr.value == 1.0)].shape[0] == 2


def test_forecaster_absent_rows_are_not_nan(grid, plan):
    combos, _ = run(grid, plan, slots_of(grid, plan))
    r = combos[combos["family"] == "lstm_forecaster"]
    assert len(r) == 14 and set(r["window_time_agg"]) == {"last"}
    assert (r["n_absent_combos"] == 7).all() and (r["n_nan"] == 0).all() and r["selectable"].all()
    # assenze per fit a mano: 7 coppie × righe free per combinazione (5 metriche con vus_pr, F10; + 1 diagn.)
    exp = sel._absent_expected(plan, "lstm_forecaster", 1)
    assert exp["window_time_agg_degenerate"]["free"] == 7 * 6
    assert list(exp) == ["window_time_agg_degenerate"]
    assert sel._absent_expected(plan, "conv_autoencoder", 6) == {} and sel._absent_expected(plan, "rolling_zscore", 6) == {}


def test_absent_rows_mismatch_with_analysis_json_is_an_error(grid, plan):
    slots = slots_of(grid, plan)
    slots[1].absent_rows = {}
    with pytest.raises(sel.SelectionError, match="absent_rows"):
        sel.combo_table(slots, grid, plan)


def test_missing_expected_row_is_an_error_not_nan_nor_skipped(grid, plan):
    c = tg.scoring_combos(plan, "conv_autoencoder")[3]
    slots = slots_of(grid, plan, per_slot={2: {"drop_free": {("conv_autoencoder", "m-a", 43, c)}}})
    with pytest.raises(sel.SelectionError, match="mancanti"):
        sel.combo_table(slots, grid, plan)


def test_forecaster_mean_row_present_is_an_error(grid, plan):
    extra = [{"model": "lstm_forecaster", "fit_key": "lstm_forecaster-1-m-a-42", "machine": "m-a", "seed": 42,
              "diagnostic": False, "scenario": "primary", "ts_agg": "last", "window_time_agg": "mean",
              "sensor_agg": "mean", "normalizer": "none", "metric": "ap_norm", "value": 0.5, "nan_reason": None}]
    with pytest.raises(sel.SelectionError, match="in più"):
        sel.combo_table(slots_of(grid, plan, per_slot={1: {"extra_free": extra}}), grid, plan)


def test_duplicate_row_is_an_error(grid, plan):
    s = make_slot(grid, plan, 1)
    dup = s.free[(s.free.model == "pca") & (s.free.metric == "ap_norm")].iloc[[0]].to_dict("records")
    with pytest.raises(sel.SelectionError, match="duplicate"):
        sel.combo_table({1: make_slot(grid, plan, 1, extra_free=dup), 2: make_slot(grid, plan, 2)}, grid, plan)


# ------------------------------------------------------------------ spareggio
def _tie(fam, slots_vals):
    def f(m, s, c, mc, sd, cs):
        if m == fam:
            return slots_vals(s, c, cs)
        return default_value(m, s, c, mc, sd, cs)
    return f


def test_tie_complexity_first(grid, plan, monkeypatch):
    # conv: slot 2 ([16, 32], 8) ha meno parametri dello slot 1 ([32, 64], 16)
    assert sel.complexity(grid, "conv_autoencoder", 2) < sel.complexity(grid, "conv_autoencoder", 1)
    f = _tie("conv_autoencoder", lambda s, c, cs: 0.5 if c == cs[0] else 0.1)
    slots = slots_of(grid, plan, value=f)
    _, chosen = run(grid, plan, slots)
    assert chosen["conv_autoencoder"]["best"]["slot"] == 2 and chosen["conv_autoencoder"]["decided_by"] == "complessità"
    # PCA: frazione minore (slot 2 = 0,5 < slot 1 = 0,9) anche con lo slot più alto
    f = _tie("pca", lambda s, c, cs: 0.5 if c == cs[0] else 0.1)
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    assert chosen["pca"]["best"]["slot"] == 2 and chosen["pca"]["decided_by"] == "complessità"
    # difetto: ordine di complessità invertito → slot 1
    real = sel.complexity
    monkeypatch.setattr(sel, "complexity", lambda g, fam, s: None if real(g, fam, s) is None else -real(g, fam, s))
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    assert chosen["pca"]["best"]["slot"] == 1


def test_tie_slot_when_complexity_undefined(grid, plan):
    f = _tie("rolling_zscore", lambda s, c, cs: 0.5)
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    assert chosen["rolling_zscore"]["best"]["slot"] == 1 and chosen["rolling_zscore"]["decided_by"] == "slot"


def test_tie_scoring_order(grid, plan, monkeypatch):
    # stesso punto: last prima di mean
    f = _tie("conv_autoencoder", lambda s, c, cs: 0.5 if (s == 2 and c[1:] == ("max", "std")) else 0.1)
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    b = chosen["conv_autoencoder"]
    assert (b["best"]["window_time_agg"], b["decided_by"]) == ("last", "window_time_agg")
    # stessa window_time_agg: coppie nell'ordine dichiarato ((mean, none) prima di (mean, std))
    f = _tie("conv_autoencoder", lambda s, c, cs: 0.5 if (s == 2 and c[0] == "mean"
                                                          and c[1:] in (("mean", "none"), ("mean", "std"))) else 0.1)
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    b = chosen["conv_autoencoder"]
    assert (b["best"]["sensor_agg"], b["best"]["normalizer"], b["decided_by"]) == ("mean", "none", "coppia di scoring")
    # difetto: ordine dichiarato invertito
    tb = dict(grid.tie_break, scorings=tuple(reversed(grid.tie_break["scorings"])))
    _, chosen = run(grid_with(grid, tie_break=tb), plan, slots_of(grid, plan, value=f))
    assert chosen["conv_autoencoder"]["best"]["normalizer"] == "std"


def grid_with(grid, **kw):
    import dataclasses
    return dataclasses.replace(grid, **kw)


def test_parity_is_exact_one_ulp_is_not_a_tie(grid, plan):
    hi = float(np.nextafter(0.5, 1.0))
    f = _tie("conv_autoencoder", lambda s, c, cs: (hi if s == 1 else 0.5) if c == cs[0] else 0.1)
    _, chosen = run(grid, plan, slots_of(grid, plan, value=f))
    assert chosen["conv_autoencoder"]["best"]["slot"] == 1 and chosen["conv_autoencoder"]["decided_by"] == "criterio"


def test_tie_break_covers_the_tuning_plan():
    assert sel.check_tie_break_covers_plan(tg.load_grid(GRID), load_analysis_plan(PLAN)) == []
    g = tg.load_grid(GRID)
    tb = dict(g.tie_break, scorings=g.tie_break["scorings"][:-1])
    assert sel.check_tie_break_covers_plan(grid_with(g, tie_break=tb), load_analysis_plan(PLAN))


# ------------------------------------------------------------------ complessità
def test_trainable_params_by_hand():
    # LSTM a uno strato: 4h(F + h) + 8h; testa lineare h·F + F; h = 8, F = 38
    assert sel.trainable_params("lstm_forecaster", {"hidden_dim": 8}, 38, 100) == 4 * 8 * (38 + 8) + 8 * 8 + 8 * 38 + 38
    assert sel.trainable_params("lstm_forecaster", {"hidden_dim": 8}, 38, 100) == 1878
    g = tg.load_grid(GRID)
    for fam in ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster"):
        n = [sel.complexity(g, fam, s) for s in g.slots()]
        assert all(isinstance(x, int) and x > 0 for x in n), fam
    assert [sel.complexity(g, "pca", s) for s in g.slots()] == [0.9, 0.5, 0.7, 0.8, 0.95, 0.99, 0.6, 0.97]
    assert sel.complexity(g, "rolling_zscore", 1) is None and sel.complexity(g, "input_norm", 1) is None


# ------------------------------------------------------------------ diagnostica
def test_fits_at_cap_with_the_d39_criterion(grid, plan):
    ep = {("conv_autoencoder", "m-a", 42): (90, 100),     # stop − best = 10 = patience: early stopping, non tetto
          ("conv_autoencoder", "m-a", 43): (91, 100),     # tetto
          ("conv_autoencoder", "m-b", 44): (None, 100),   # best nullo: a parte
          ("lstm_forecaster", "m-b", 42): (100, 100)}     # tetto
    slots = slots_of(grid, plan, per_slot={2: {"epochs": ep}})
    counts, items = sel.fits_at_cap(slots)
    c = counts.set_index(["family", "slot"])
    assert c.loc[("conv_autoencoder", 2), "n_at_cap"] == 1 and c.loc[("conv_autoencoder", 2), "n_best_null"] == 1
    assert c.loc[("lstm_forecaster", 2), "n_at_cap"] == 1 and c.loc[("conv_autoencoder", 1), "n_at_cap"] == 0
    assert set(counts["family"]) == {"conv_autoencoder", "lstm_forecaster"}
    assert sel.stopped_at_cap(90, 100, 100, 10) is False and sel.stopped_at_cap(91, 100, 100, 10) is True
    # difetto: «stop = max_epochs» da solo conterebbe anche il primo fit
    assert sum(1 for b, s in [(90, 100), (91, 100)] if s == 100) == 2
    # report: dichiarato in modo esplicito per la configurazione selezionata
    combos, chosen = run(grid, plan, slots)
    pk, pb = sel.pca_effective_k(slots, grid)
    md = sel.report_markdown(grid, slots, combos, chosen, counts, items, pk, pb, {})
    assert "**conv_autoencoder** (slot 2): **sì**, 1 fit su 6 al tetto: m-a seed 43 (best 91 / stop 100)" in md
    assert "`best_epoch` nullo: 1" in md


def test_pca_effective_budget_and_declaration(grid, plan):
    same = {(s, m): 7 for s in (1, 2) for m in MACHINES}
    slots = slots_of(grid, plan, n_components=same)
    pk, pb = sel.pca_effective_k(slots, grid)
    assert pb["pca"] == {"k_nominal": 2, "k_effective": 1, "identical_slots": [[1, 2]]}
    assert any("pca: budget effettivo 1 configurazioni distinte su 2" in d for d in sel.declarations(grid, pb))
    pk, pb = sel.pca_effective_k(slots_of(grid, plan), grid)
    assert pb["pca"]["k_effective"] == 2 and pb["pca"]["identical_slots"] == []
    assert set(pk["k"]) == {4, 5}


def test_report_states_cap_per_family_and_pca_budget_explicitly(grid, plan):
    """Report: (a) per ogni famiglia addestrata, fit al tetto della configurazione selezionata con il conteggio, anche
    quando sono zero; (b) budget effettivo della PCA tra le dichiarazioni se due slot hanno k identico."""
    ep = {("lstm_forecaster", m, s): (95, 100) for m in MACHINES for s in SEEDS}
    same = {(s, m): 7 for s in (1, 2) for m in MACHINES}
    slots = slots_of(grid, plan, n_components=same, per_slot={2: {"epochs": ep}})
    combos, chosen = run(grid, plan, slots)
    counts, items = sel.fits_at_cap(slots)
    pk, pb = sel.pca_effective_k(slots, grid)
    md = sel.report_markdown(grid, slots, combos, chosen, counts, items, pk, pb, {})
    sec = md.split("## Fit al tetto delle configurazioni selezionate")[1].split("##")[0]
    assert "- **conv_autoencoder** (slot 2): nessun fit al tetto su 6." in sec
    assert "- **lstm_forecaster** (slot 2): **sì**, 6 fit su 6 al tetto:" in sec
    assert {l.split("**")[1] for l in sec.splitlines() if l.startswith("- **")} == {"conv_autoencoder",
                                                                                  "lstm_forecaster"}
    dec = md.split("## Dichiarazioni")[1]
    assert "pca: budget effettivo 1 configurazioni distinte su 2 (k identico su tutte le macchine: slot 1, 2" in dec
    # tabella delle selezionate: colonna del tetto con il conteggio
    assert "| 6/6 |" in md and "| 0/6 |" in md


def test_derived_untrained_aes_follow_the_selected_ae(plan):
    g = tg.validate_grid(small_grid_raw(families=("conv_autoencoder", "lstm_autoencoder", "rolling_zscore")))
    slots = {s: make_slot(g, plan, s) for s in g.slots()}
    combos, chosen = run(g, plan, slots)
    doc = sel.selected_document(g, chosen, slots, {"x": 1})
    d = doc["derived"]
    assert set(d) == {"conv_autoencoder_untrained", "lstm_autoencoder_untrained"}
    for name, ae in (("conv_autoencoder_untrained", "conv_autoencoder"),
                     ("lstm_autoencoder_untrained", "lstm_autoencoder")):
        assert d[name]["from"] == ae and d[name]["slot"] == doc["selected"][ae]["slot"]
        assert d[name]["scoring"] == doc["selected"][ae]["scoring"]
        arch = {k: v for k, v in d[name]["params"].items() if k != schema.SCORE_BATCH_KEY}
        assert arch == doc["selected"][ae]["params"] and d[name]["params"][schema.SCORE_BATCH_KEY] == 64
        schema._validate_model(name, d[name]["params"], name)
    assert "criterion" in doc and "value" not in json.dumps(doc["selected"])


def test_plan_view_exposes_only_kind_and_machine_role():
    v = sel._PlanView(kind="exploratory", machine_role="dev")
    with pytest.raises(AttributeError):
        v.primary_experiment                                  # noqa: B018


# ------------------------------------------------------------------ end-to-end (sintetico)
def _script(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "f9_select.py"), *map(str, args)],
                          capture_output=True, encoding="utf-8", env=env)


@pytest.mark.slow
def test_end_to_end_on_synthetic_fits_and_input_refusals(tmp_path):
    from src.pipeline import analyze as an
    from src.pipeline import fit as fitmod
    from src.utils.config import load_experiment
    from tests.fixtures.datasets import SYNTH_DEV, write_synth_dataset
    from tests.fixtures.f5 import synth_spec
    from tests.fixtures.git_repo import make_repo

    paths = write_synth_dataset(tmp_path / "synth")
    repo = make_repo(tmp_path / "repo")
    store = tmp_path / "store"
    spec = synth_spec(str(paths["data"]), str(store), mode="split3", seeds=(42, 43))
    base = {k: spec[k] for k in tg.BASE_BLOCKS}
    base["data"] = {"dataset": spec["data"]["dataset"], "data_dir": spec["data"]["data_dir"]}
    base["training"].update(max_epochs=1, patience=1)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "dev.yaml").write_text(yaml.safe_dump({"dev": SYNTH_DEV, "eval": ["machine-9-2"]}), encoding="utf-8")
    raw = small_grid_raw(families=("pca", "lstm_forecaster", "rolling_zscore"))
    raw.update(seeds=[42, 43], store_root=str(store))
    raw["pilot"]["seeds"] = [42]
    raw["tie_break"]["complexity"]["window_size"] = base["windows"]["window_size"]
    raw["families"]["lstm_forecaster"]["points"] = [{"hidden_dim": 4}, {"hidden_dim": 2}]
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    gargs = dict(grid_path=tmp_path / "grid.yaml", base_path=tmp_path / "base.yaml", dev_path=tmp_path / "dev.yaml")
    tdir = tmp_path / "tuning"
    tdir.mkdir()
    for name, text in tg.generate(**{"grid_path": gargs["grid_path"], "base_path": gargs["base_path"],
                                     "dev_path": gargs["dev_path"]}).items():
        (tdir / name).write_text(text, encoding="utf-8")
    ds = paths["spec"].parent
    for s in (1, 2):
        cfg_path = tdir / tg.SLOT_FILE.format(s)
        fitmod.run_fit(cfg_path, datasets_dir=ds, repo_root=repo)
        an.run_analysis(cfg_path, PLAN, datasets_dir=ds, repo_root=repo)
    grid = tg.load_grid(gargs["grid_path"])
    kw = dict(tuning_dir=tdir, datasets_dir=ds, **gargs)
    plan, psha, slots = sel.load_inputs(grid, PLAN, **kw)
    assert sorted(slots) == [1, 2] and all(sd.machines == tuple(SYNTH_DEV) for sd in slots.values())
    combos, chosen = run(grid, plan, slots)
    assert set(chosen) == {"pca", "lstm_forecaster", "rolling_zscore", "input_norm"}

    cli = ["--grid", gargs["grid_path"], "--base", gargs["base_path"], "--dev", gargs["dev_path"],
           "--tuning-dir", tdir, "--datasets-dir", ds, "--repo-root", repo]
    out, selected = tmp_path / "rep", tmp_path / "selected.yaml"
    r = _script("--out", out, "--selected", selected, *cli)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert {p.name for p in out.iterdir()} == {"combos.csv", "fits_at_cap.csv", "fits_at_cap_counts.csv",
                                               "pca_k.csv", "selection.json", "report.md"}
    doc = yaml.safe_load(selected.read_text(encoding="utf-8"))
    assert set(doc["selected"]) == set(chosen) and doc["provenance"]["plan_sha256"] == psha
    assert _script("--check", "--selected", selected, *cli).returncode == 0
    r = _script("--out", tmp_path / "rep2", "--selected", selected, *cli)
    assert r.returncode == 2 and "esiste già" in r.stderr

    def refused(match, **extra):
        with pytest.raises(sel.SelectionInputError, match=match):
            sel.load_inputs(grid, extra.pop("plan", PLAN), **{**kw, **extra})

    # piano diverso: nessuna analisi con quel plan_sha256
    p2 = load_yaml_strict(PLAN)
    p2["scorings"] = p2["scorings"][:1]
    (tmp_path / "plan2.yaml").write_text(yaml.safe_dump(p2), encoding="utf-8")
    refused("attesa una sola analisi", plan=tmp_path / "plan2.yaml")
    # config non generata dalla griglia
    bad = tmp_path / "tuning_bad"
    shutil.copytree(tdir, bad)
    (bad / "slot_2.yaml").write_text((bad / "slot_2.yaml").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    refused("non uguali alla griglia", tuning_dir=bad)
    # due analisi complete per lo stesso slot (copia)
    adir = store / "runs" / "exploratory" / "tuning_slot_1" / "analyses"
    aid = slots[1].analysis_id
    shutil.copytree(adir / aid, adir / "ffffffffffff")
    refused("attesa una sola analisi")
    shutil.rmtree(adir / "ffffffffffff")
    # analisi incompleta (analysis.json tolto)
    js = adir / aid / "analysis.json"
    saved = js.read_bytes()
    js.unlink()
    refused("attesa una sola analisi")
    js.write_bytes(saved)
    # registro: config_sha256 diverso; poi riga mancante (avviso di D-73 P6 → errore)
    reg = store / "registry.csv"
    text = reg.read_text(encoding="utf-8")
    rid = json.loads(saved)["run_id"]
    lines = text.splitlines(keepends=True)
    csha = slots[1].config_sha256
    reg.write_text("".join(l.replace(csha, "0" * 64) if rid in l else l for l in lines), encoding="utf-8")
    refused("config_sha256 diverso")
    reg.write_text("".join(l for l in lines if rid not in l), encoding="utf-8")
    refused("regola più severa di D-73 P6")
    reg.write_text(text, encoding="utf-8")
    # run.json con --allow-eval-machines
    rj = store / "runs" / "exploratory" / "tuning_slot_1" / rid / "run.json"
    rjt = rj.read_text(encoding="utf-8")
    rj.write_text(json.dumps({**json.loads(rjt), "allow_eval_machines": True}), encoding="utf-8")
    refused("allow-eval-machines")
    rj.write_text(rjt, encoding="utf-8")
    # fit mancante dallo store: meta.json di un fit dell'analisi tolto
    key = json.loads(saved)["components"]["fits"][0]["fit_key"]
    meta = store / "fits" / key / "meta.json"
    mt = meta.read_bytes()
    meta.unlink()
    refused("mancante")
    meta.write_bytes(mt)
    plan, psha, slots = sel.load_inputs(grid, PLAN, **kw)      # tutto ripristinato
    assert len(slots) == 2
