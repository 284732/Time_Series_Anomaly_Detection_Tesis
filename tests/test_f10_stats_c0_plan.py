"""
F10 passo 5: c0 dei blocchi di RQ1b con l'opzione B (mappa per modello, nota del passo 5 su D-73) e i quattro
descrittori di D-43 nel piano statistico. Validazione pura.

Regole della mappa (``tau_reference.scoring`` come lista): (1) coppie = modelli del blocco, una volta ciascuna;
(2) terne tra i livelli del fattore ``scoring``; (3) per i modelli di ``rq2`` la terna è quella di ``rq2``;
(4) mai baseline descrittive né ``*_untrained``; (5) terne tutte uguali rifiutate (P1). RQ1a e blocchi native: nessuna
mappa (nessun fattore ``scoring``).
"""

import copy

import pytest

from src.stats import plan as sp
from src.utils.schema import ConfigError
from tests import test_f7_plan as tp

CID_INORM = "5123456789ab"
L_MEAN_STD = {"window_time_agg": "last", "sensor_agg": "mean", "normalizer": "std"}      # terna di pca in rq2
L_TOP5_STD = {"window_time_agg": "last", "sensor_agg": "top5", "normalizer": "std"}      # terna di conv in rq2
M_TOP5_ROB = {"window_time_agg": "mean", "sensor_agg": "top5", "normalizer": "robust"}


def _entry(model, cid, triple):
    return {"model": model, "config_id": cid, **triple}


def _map_plan(mapping=None):
    """Piano d'esempio con il primo blocco di RQ1b in forma di mappa: pca e conv alle loro terne di rq2."""
    p = tp._plan()
    b = p["rq1b"]["blocks"][0]
    b["factors"]["scoring"] = [L_MEAN_STD, M_TOP5_ROB, L_TOP5_STD]
    b["tau_reference"]["scoring"] = mapping if mapping is not None else [
        _entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD)]
    return p


def _err(p, match=None):
    with pytest.raises(ConfigError, match=match):
        sp.validate_stats_plan(p)


def _block(plan, name="design_scoring"):
    return next(b for b in plan.to_dict()["rq1b"]["blocks"] if b["name"] == name)


# ------------------------------------------------------------------ forma valida
def test_map_is_accepted_normalized_and_stable():
    p = _map_plan([_entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD), _entry("pca", tp.CID_PCA, L_MEAN_STD)])
    plan = sp.validate_stats_plan(p)
    got = _block(plan)["tau_reference"]["scoring"]
    assert [e["model"] for e in got] == ["conv_autoencoder", "pca"]       # ordinata per (model, config_id)
    again = sp.validate_stats_plan(plan.to_dict())
    assert again.to_dict() == plan.to_dict()


def test_map_order_does_not_change_the_hash():
    a = sp.validate_stats_plan(_map_plan())
    m = _map_plan()["rq1b"]["blocks"][0]["tau_reference"]["scoring"][::-1]
    b = sp.validate_stats_plan(_map_plan(m))
    assert sp.stats_plan_sha256(a) == sp.stats_plan_sha256(b)


def test_map_and_common_form_are_different_plans():
    common = _map_plan()
    common["rq1b"]["blocks"][0]["tau_reference"]["scoring"] = L_MEAN_STD
    assert sp.stats_plan_sha256(sp.validate_stats_plan(common)) != \
        sp.stats_plan_sha256(sp.validate_stats_plan(_map_plan()))


def test_common_form_still_accepted():
    sp.validate_stats_plan(tp._plan())


def test_model_outside_rq2_takes_any_declared_level():
    """Regola 3 solo per i modelli di rq2: per gli altri la terna si verifica al passo 8 contro selected.yaml."""
    p = _map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD),
                   _entry("input_norm", CID_INORM, M_TOP5_ROB)])
    p["rq1b"]["blocks"][0]["models"].append({"model": "input_norm", "config_id": CID_INORM})
    sp.validate_stats_plan(p)


# ------------------------------------------------------------------ rifiuti, uno per regola
def test_missing_model_is_rejected():
    _err(_map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("input_norm", CID_INORM, L_TOP5_STD)]),
         "modelli del blocco")


def test_extra_model_is_rejected():
    _err(_map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD),
                    _entry("input_norm", CID_INORM, M_TOP5_ROB)]), "modelli del blocco")


def test_same_model_twice_is_rejected():
    _err(_map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("pca", tp.CID_PCA, M_TOP5_ROB),
                    _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD)]), "una sola volta")


def test_exact_duplicate_entry_is_rejected():
    e = _entry("pca", tp.CID_PCA, L_MEAN_STD)
    _err(_map_plan([e, copy.deepcopy(e), _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD)]))


def test_triple_outside_the_block_levels_is_rejected():
    other = {"window_time_agg": "mean", "sensor_agg": "max", "normalizer": "none"}
    p = _map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, other)])
    _err(p, "livelli dichiarati")


def test_reference_of_rq2_with_another_triple_is_rejected():
    _err(_map_plan([_entry("pca", tp.CID_PCA, M_TOP5_ROB), _entry("conv_autoencoder", tp.CID_CONV, L_TOP5_STD)]),
         "rq2")


def test_family_member_of_rq2_with_another_triple_is_rejected():
    _err(_map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, M_TOP5_ROB)]),
         "rq2")


def test_all_equal_triples_are_rejected():
    p = _map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_CONV, L_MEAN_STD)])
    p["rq2"]["family"][0].update(L_MEAN_STD)          # stessa terna anche in rq2: resta solo la regola 5
    _err(p, "forma comune")


def test_descriptive_baseline_in_the_map_is_rejected():
    p = _map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD), _entry("conv_autoencoder", tp.CID_UNTR, L_TOP5_STD)])
    p["rq1b"]["blocks"][0]["models"][1]["config_id"] = tp.CID_UNTR
    _err(p, "baseline descrittiva")


def test_untrained_model_in_the_map_is_rejected():
    p = _map_plan([_entry("pca", tp.CID_PCA, L_MEAN_STD),
                   _entry("conv_autoencoder_untrained", tp.CID_CONV, L_TOP5_STD)])
    _err(p)


def test_check_baselines_covers_the_map_directly():
    """Difesa esplicita (nota C1 su D-73): anche se la regola 1 fermasse prima, _check_baselines guarda la mappa."""
    data = sp.validate_stats_plan(_map_plan()).to_dict()
    data = copy.deepcopy(data)
    data["descriptive_baselines"].append({"model": "conv_autoencoder", "config_id": tp.CID_CONV})
    data["rq2"] = data["rq1a"] = data["rq4"] = None    # solo il controllo della mappa
    blk = next(b for b in data["rq1b"]["blocks"] if b["name"] == "design_scoring")
    blk["models"] = [{"model": "pca", "config_id": tp.CID_PCA}]                        # la mappa resta
    blk["delta_reference"] = None
    with pytest.raises(ConfigError, match="tau_reference"):
        sp._check_baselines(data)


def test_map_in_rq1a_is_rejected():
    p = tp._plan()
    p["rq1a"]["blocks"][1]["tau_reference"]["scoring"] = [_entry("pca", tp.CID_PCA, L_MEAN_STD)]
    _err(p)


def test_map_entry_with_wrong_keys_is_rejected():
    m = _map_plan()["rq1b"]["blocks"][0]["tau_reference"]["scoring"]
    del m[0]["normalizer"]
    _err(_map_plan(m))


# ------------------------------------------------------------------ descrittori (D-43)
def test_four_descriptors_are_admitted():
    assert sp.TABLE_DESCRIPTORS == ("prevalence", "n_events", "q_out", "d_eff")
    assert sp.DATA_DESCRIPTORS == ("q_out", "d_eff")
    p = tp._plan()
    p["rq3"]["descriptors"] = ["prevalence", "n_events", "q_out", "d_eff"]
    sp.validate_stats_plan(p)


@pytest.mark.parametrize("descriptor", ["drift", "q_out_cells", "d_eff_status"])
def test_unknown_descriptor_is_rejected(descriptor):
    p = tp._plan()
    p["rq3"]["descriptors"] = ["prevalence", descriptor]
    _err(p, descriptor)
