"""
F10 passo 8b, requisito «solo aggiunte» (D-78, Conseguenze): sulle stesse analisi, il piano del report con
``rq2.delta_sensitivity`` e ``rq1a.metric_concordance`` produce le stesse uscite del piano con le due chiavi a ``null``,
più le uscite nuove. Ingresso: l'ambiente sintetico del report (fixture di sessione ``report_stats``), letto in sola
lettura; le statistiche si calcolano in memoria (``compute_outputs``, ``render_files``) e i due report da copie scritte
in ``tmp_path``.

Differenze ammesse, tutte dovute alle unità nuove ``rq1a_concordance/<metrica>`` (portata di D-44 per unità):
  * ``machine_table``: righe in più delle unità nuove;
  * registro delle esclusioni (tabella ``exclusions`` e ``filter.register``): le unità nuove nelle liste ``units``;
  * ``filter.units``: le voci delle unità nuove;
  * piano e identificativi che ne derivano (``plan``, ``stats_plan_sha256``, ``stats_id``, ``components``).
Tutto il resto è identico byte per byte (tabelle) o per valore (``stats.json``, blocchi del report). La parità con le
uscite precedenti all'aumento di ``STATS_CODE_VERSION`` (6 → 7) con le chiavi a null è stata verificata una volta
contro la golden della versione 6 (riepilogo del passo 8b).

Nella suite predefinita, marcato ``slow`` (usa la fixture di sessione del report).
"""

import copy
import json

import pandas as pd
import pytest

from src.reporting import report as rp
from src.reporting.source import load_source
from src.stats import concordance as cc
from src.stats import inputs as si
from src.stats import plan as sp
from src.stats import run as rn
from tests.fixtures.stats_report import report_plan

pytestmark = pytest.mark.slow

NEW_TABLES = {"rq2_delta_sensitivity"} | set(cc.TABLES)
UNIT_TABLES = {"machine_table", "exclusions"}
NEW_HEADINGS = (rp.DELTA_SENS_TITLE, rp.CONCORDANCE_TITLE)


def _plans(env):
    full = report_plan(env)
    null = copy.deepcopy(full)
    null["rq2"]["delta_sensitivity"] = None
    null["rq1a"]["metric_concordance"] = None
    return sp.validate_stats_plan(full), sp.validate_stats_plan(null)


def _strip_units(units):
    return [u for u in units if not u.startswith(cc.UNIT_PREFIX)]


def _strip_register(reg):
    return [dict(c, units=_strip_units(c["units"])) for c in reg]


@pytest.fixture(scope="module")
def outputs(report_stats, tmp_path_factory):
    env = report_stats["env"]
    mp = pytest.MonkeyPatch()
    mp.chdir(env["root"])
    try:
        out = {}
        for name, plan in zip(("full", "null"), _plans(env)):
            inputs = si.load_inputs(plan, [(copy.deepcopy(env["specs"][e]), env["aids"][e]) for e in env["order"]],
                                    env["paths"]["spec"].parent)
            main = rn.compute_outputs(plan, inputs)
            sens = rn.compute_outputs(plan, inputs, sensitivity=True)
            comps = si.stats_id_components(plan, inputs, si.stats_environment())
            sid = si.stats_id(comps)
            files, doc = rn.render_files(plan, inputs, main, sens, sid, comps)
            d = tmp_path_factory.mktemp(f"add_{name}") / "store" / "stats" / sid      # copia per il report
            for rel, data in files.items():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_bytes(data)
            (d / "stats.json").write_bytes(doc)
            out[name] = {"main": main, "sens": sens, "files": files, "doc": json.loads(doc), "dir": d}
        return out
    finally:
        mp.undo()


def test_full_plan_adds_exactly_the_new_tables(outputs):
    for v in ("main", "sens"):
        full, null = outputs["full"][v].tables, outputs["null"][v].tables
        assert set(full) - set(null) == NEW_TABLES and set(null) <= set(full), v


def test_existing_tables_are_byte_identical(outputs):
    files_full, files_null = outputs["full"]["files"], outputs["null"]["files"]
    for rel, data in files_null.items():
        name = rel.rsplit("/", 1)[1].replace(".csv.gz", "")
        if name in UNIT_TABLES:
            continue
        assert files_full[rel] == data, rel


def test_machine_table_and_register_differ_only_by_the_new_units(outputs):
    for v in ("main", "sens"):
        full, null = outputs["full"][v].tables, outputs["null"][v].tables
        mt = full["machine_table"]
        new = mt["unit"].str.startswith(cc.UNIT_PREFIX)
        assert new.any() and set(mt.loc[new, "rq"]) == {cc.RQ}
        assert set(mt.loc[new, "inference"]) == {"exploratory"}
        pd.testing.assert_frame_equal(mt[~new].reset_index(drop=True), null["machine_table"], check_exact=True)
        ex_f, ex_n = full["exclusions"].copy(), null["exclusions"]
        ex_f["units"] = pd.Series([_strip_units(u) for u in ex_f["units"]], index=ex_f.index, dtype=object)
        pd.testing.assert_frame_equal(ex_f, ex_n, check_exact=True)


def test_stats_json_differs_only_by_additions_and_plan_identity(outputs):
    f, n = copy.deepcopy(outputs["full"]["doc"]), copy.deepcopy(outputs["null"]["doc"])
    assert f["rq"]["rq2"]["delta_sensitivity"]["inference"] == "exploratory"
    assert f["rq"]["rq1a"]["metric_concordance"]["inference"] == "exploratory"
    assert "delta_sensitivity" not in n["rq"]["rq2"] and "metric_concordance" not in n["rq"]["rq1a"]
    del f["rq"]["rq2"]["delta_sensitivity"], f["rq"]["rq1a"]["metric_concordance"]
    if f["sensitivity"] is not None:
        del f["sensitivity"]["rq"]["rq2"]["delta_sensitivity"], f["sensitivity"]["rq"]["rq1a"]["metric_concordance"]
    for doc in (f, n):
        for k in ("plan", "stats_plan_sha256", "stats_id", "components"):
            doc.pop(k)
        for blk in [doc["filter"]] + ([doc["sensitivity"]["filter"]] if doc["sensitivity"] else []):
            blk["register"] = _strip_register(blk["register"])
            blk["units"] = {u: x for u, x in blk["units"].items() if not u.startswith(cc.UNIT_PREFIX)}
        for rel in list(doc["files"]):
            name = rel.rsplit("/", 1)[1].replace(".csv.gz", "")
            if name in NEW_TABLES | UNIT_TABLES:
                del doc["files"][rel]
    assert f == n


def test_confirmatory_decision_is_unchanged_by_the_sensitivity(outputs):
    """La decisione con δ = 0,05 non cambia; le righe primary della sensibilità la ripetono."""
    full = outputs["full"]["main"].tables
    summ = full["rq2_summary"]
    sens = full["rq2_delta_sensitivity"]
    comp = summ[summ["model_role"] == "compared"]
    prim = sens[sens["delta_role"] == "primary"]
    assert list(prim["outcome"]) == list(comp["outcome"]) and set(prim["delta"]) == {0.05}
    assert set(sens.loc[sens["delta_role"] == "sensitivity", "inference"]) == {"exploratory"}
    assert sorted(set(sens["delta"])) == [0.02, 0.05, 0.10]


def _comparable(blocks, doc):
    """Blocchi del report senza le sezioni nuove, con gli identificativi del piano sostituiti."""
    marks = {doc["stats_id"]: "<stats_id>", doc["stats_plan_sha256"][:12]: "<sha>"}
    out, skip = [], None
    for b in blocks:
        if isinstance(b, rp.Heading):
            if skip is not None and b.level <= skip:
                skip = None
            if b.text in NEW_HEADINGS:
                skip = b.level
        if skip is not None:
            continue
        r = repr(b)
        for k, v in marks.items():
            r = r.replace(k, v)
        out.append(r)
    return out


def test_report_differs_only_by_the_new_sections(outputs):
    built = {k: rp.build(load_source(outputs[k]["dir"]), "comma") for k in ("full", "null")}
    heads = [b.text for b in built["full"].blocks if isinstance(b, rp.Heading)]
    assert rp.DELTA_SENS_TITLE in heads and rp.CONCORDANCE_TITLE in heads
    assert not any(b.text in NEW_HEADINGS for b in built["null"].blocks if isinstance(b, rp.Heading))
    assert _comparable(built["full"].blocks, outputs["full"]["doc"]) == \
        _comparable(built["null"].blocks, outputs["null"]["doc"])
    from src.reporting import tables as tb
    for name, t in built["null"].tables.items():
        if name.endswith(("units", "exclusions")):
            continue                                   # le unità nuove compaiono negli elenchi (vedi sopra)
        assert tb.to_markdown(built["full"].tables[name], "comma") == tb.to_markdown(t, "comma"), name
