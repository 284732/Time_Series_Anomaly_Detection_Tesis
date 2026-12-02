"""
F10 passo 5: lettura della tabella ``machines`` negli ingressi della statistica (nota del passo 5 su D-73; D-43).

  * da ``analysis_code_version`` 4 la tabella è obbligatoria, validata, con sha256 in ``stats.json`` e in ``stats_id``;
  * prima è assente e ammessa; un piano che chiede ``q_out`` o ``d_eff`` su un ingresso più vecchio è rifiutato (P3);
  * valori uguali tra gli ingressi (P4); ``split3`` obbligatorio per i descrittori dai dati (C5);
  * ``stats`` non legge dati: nessun import di ``data_descriptors``, ``segments`` o del manifest per i dati.

Ambiente sintetico d'integrazione (``tests/fixtures/stats_report.py``), costruito una volta per il modulo; le prove di
manomissione riscrivono un file e lo ripristinano.
"""

import ast
import copy
import gzip
import io
from pathlib import Path

import pandas as pd
import pytest

from src.pipeline import table_schema as ts
from src.stats import inputs as si
from src.stats import plan as sp
from tests.fixtures.stats_report import build_analyses, report_plan

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return build_analyses(tmp_path_factory.mktemp("f10_inputs"))


def _plan(env, descriptors=("prevalence", "n_events", "q_out", "d_eff")):
    p = report_plan(env)
    p["rq3"]["descriptors"] = list(descriptors)
    return sp.validate_stats_plan(p)


def _load(env, plan, monkeypatch):
    monkeypatch.chdir(env["root"])
    return si.load_inputs(plan, [(copy.deepcopy(env["specs"][e]), env["aids"][e]) for e in env["order"]],
                          datasets_dir=env["paths"]["spec"].parent)


def _machines_path(env, exp):
    from src.pipeline.store import Store
    from src.pipeline import fit as fitmod
    cfg = fitmod.validated_config(copy.deepcopy(env["specs"][exp]))
    return Store(env["root"] / "store").analysis_dir(cfg.kind, cfg.name, env["aids"][exp]) / "tables" / \
        "machines.csv.gz"


class _Tampered:
    """Riscrive ``machines`` di un esperimento (byte validi per lo schema) e ripristina all'uscita."""

    def __init__(self, path: Path, edit):
        self.path, self.edit = path, edit

    def __enter__(self):
        self.orig = self.path.read_bytes()
        df = ts.read_csv_gz(self.path, "machines")
        self.path.write_bytes(ts.to_csv_gz_bytes(self.edit(df.copy()), "machines"))
        return self

    def __exit__(self, *exc):
        self.path.write_bytes(self.orig)


def _failures(env, plan, monkeypatch):
    with pytest.raises(si.StatsInputError) as e:
        _load(env, plan, monkeypatch)
    return "\n".join(e.value.failures)


# ------------------------------------------------------------------ lettura
def test_machines_is_read_with_its_sha256_in_the_identity(env, monkeypatch):
    loaded = _load(env, _plan(env), monkeypatch)
    for i in loaded.inputs.values():
        assert "machines" in i.tables and "machines" in i.table_sha256
        assert i.table_id_sha256["machines"] == i.table_sha256["machines"]     # nessuna colonna di durata
    comps = si.stats_id_components(loaded.plan, loaded, {"x": "y"})
    assert all("machines" in r["table_id_sha256"] for r in comps["inputs"])


def test_missing_machines_file_is_an_error_from_version_4(env, monkeypatch):
    path = _machines_path(env, env["order"][1])
    orig = path.read_bytes()
    path.unlink()
    try:
        assert "machines" in _failures(env, _plan(env, ("prevalence",)), monkeypatch)
    finally:
        path.write_bytes(orig)


def test_older_analysis_without_machines_is_admitted_for_table_descriptors(env, monkeypatch):
    monkeypatch.setattr(si, "MACHINES_FROM_VERSION", 99)          # le analisi correnti contano come «vecchie»
    loaded = _load(env, _plan(env, ("prevalence", "n_events")), monkeypatch)
    assert all("machines" not in i.tables for i in loaded.inputs.values())


@pytest.mark.parametrize("descriptor", ["q_out", "d_eff"])
def test_older_analysis_is_refused_for_data_descriptors(env, monkeypatch, descriptor):
    monkeypatch.setattr(si, "MACHINES_FROM_VERSION", 99)
    msg = _failures(env, _plan(env, ("prevalence", descriptor)), monkeypatch)
    assert descriptor in msg and "analysis_code_version" in msg


# ------------------------------------------------------------------ controlli
def test_machines_of_another_analysis_is_refused(env, monkeypatch):
    def edit(df):
        df["analysis_id"] = "f" * 12
        return df
    with _Tampered(_machines_path(env, env["order"][0]), edit):
        assert "analysis_id" in _failures(env, _plan(env), monkeypatch)


def test_machine_set_must_match_the_config(env, monkeypatch):
    with _Tampered(_machines_path(env, env["order"][0]), lambda df: df.iloc[1:]):
        assert "macchine" in _failures(env, _plan(env), monkeypatch)


def test_group_must_match_the_free_table(env, monkeypatch):
    def edit(df):
        df.loc[df.index[0], "group"] = "99"
        return df
    with _Tampered(_machines_path(env, env["order"][0]), edit):
        assert "group" in _failures(env, _plan(env), monkeypatch)


def test_values_must_be_equal_across_inputs(env, monkeypatch):
    def edit(df):
        i = df.index[0]
        df.loc[i, "n_out_cells"] = df.loc[i, "n_out_cells"] + 1
        df.loc[i, "q_out"] = df.loc[i, "n_out_cells"] / df.loc[i, "n_test_cells"]
        return df
    with _Tampered(_machines_path(env, env["order"][1]), edit):
        msg = _failures(env, _plan(env, ("prevalence",)), monkeypatch)
        assert "diversa da quella di" in msg and msg.count("\n") == 0      # solo il controllo P4


def test_data_descriptors_require_split3_in_the_primary(env, monkeypatch):
    def edit(df):
        df["split_mode"] = "legacy2"
        return df
    paths = [_machines_path(env, e) for e in env["order"]]
    with _Tampered(paths[0], edit), _Tampered(paths[1], edit):          # uguali tra ingressi: resta solo C5
        msg = _failures(env, _plan(env, ("prevalence", "q_out")), monkeypatch)
        assert "split3" in msg
        _load(env, _plan(env, ("prevalence", "n_events")), monkeypatch)  # senza descrittori dai dati: ammesso


# ------------------------------------------------------------------ stats non legge dati
def test_stats_modules_do_not_import_data_readers():
    banned = {"src.pipeline.data_descriptors", "src.data.segments", "src.data.loader", "src.preprocessing.scaler"}
    for path in sorted((ROOT / "src" / "stats").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mods.add(node.module or "")
                mods |= {f"{node.module}.{a.name}" for a in node.names}
            elif isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
        assert not mods & banned, (path.name, mods & banned)
