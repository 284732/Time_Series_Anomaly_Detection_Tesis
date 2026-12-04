"""
F10 passo 6c: run official completo e protezioni che richiedono fit e analisi official nello store.

Un run completo ``fit`` → ``analyze`` → ``stats`` per i due esperimenti official (fixture di modulo, repository git
sintetico di ``tests/fixtures/official.py`` con ``full=True``), ripetuto in un secondo repository con gli esperimenti
del registro in ordine inverso (test 11). I test che alterano lo store lavorano su una copia (``work``). Coperti:
  * divieto di riuso in ``fit`` (C2: ``failed`` esplorativi compresi) e in ``analyze`` (C3); verifica B
    (``fits/<key>`` assente → procede; cartella senza ``meta.json`` o illeggibile → rifiuto); ripresa dopo
    un'interruzione e rifacimento di un fit official ``failed``;
  * verifica A: analisi esplorativa copiata in ``runs/official/`` → rifiuto dal ``kind`` di ``analysis.json``;
  * regola più severa sugli ingressi di ``stats`` official (riga del registro mancante, non ``completed``, ``dirty``,
    ``allow_eval_machines`` o ``run.json`` mancante → errore);
  * albero modificato in ``stats`` al livello di ``begin_run`` (codice 2 nella CLI).
"""

import copy
import csv
import json
import shutil
from pathlib import Path

import pytest

from src import cli
from src.pipeline import analyze as an
from src.pipeline import fit as fitmod
from src.pipeline.store import REGISTRY_COLUMNS, OfficialRunRefused, Store
from src.stats import inputs as si
from src.stats import run as rn
from src.utils import config as cfgmod
from src.utils import frozen
from tests.fixtures import official as of

STORE = "store"


def _fit(env, exp, **kw):
    return fitmod.run_fit(exp, datasets_dir=env["datasets_dir"], repo_root=env["root"], **kw)


def _analyze(env, exp, **kw):
    return an.run_analysis(exp, env["plan"], datasets_dir=env["datasets_dir"], repo_root=env["root"], **kw)


def _stats(env, aids=None):
    aids = aids or env["aids"]
    return rn.run_stats(env["stats"], [(env["exp"], aids["official"]), (env["exp_tau0"], aids["official_tau0"])],
                        datasets_dir=env["datasets_dir"], repo_root=env["root"])


def _full_run(root: Path, reverse: bool = False) -> dict:
    env = of.build_repo(root, full=True, reverse=reverse)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(env["root"])
        fits = {n: _fit(env, env[k]) for n, k in (("official", "exp"), ("official_tau0", "exp_tau0"))}
        env["aids"] = {n: _analyze(env, env[k]).analysis_id
                       for n, k in (("official", "exp"), ("official_tau0", "exp_tau0"))}
        env["report"] = _stats(env)
    env["fit_keys"] = {n: sorted(r["fit_key"] for r in rep.rows) for n, rep in fits.items()}
    return env


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return _full_run(tmp_path_factory.mktemp("f10_full") / "repo")


@pytest.fixture
def work(full, tmp_path_factory, monkeypatch):
    """Copia del repository del run completo (git compreso, albero pulito), cartella corrente = la copia."""
    dst = tmp_path_factory.mktemp("w") / "repo"
    shutil.copytree(full["root"], dst)
    env = {k: (dst / Path(v).relative_to(full["root"]) if isinstance(v, Path) and
               Path(v).is_relative_to(full["root"]) else v) for k, v in full.items()}
    env["root"] = dst
    monkeypatch.chdir(dst)
    return env


def _store(env):
    return Store(env["root"] / STORE)


def _fit_dir(env, exp="official", i=0):
    return _store(env).fit_dir(env["fit_keys"][exp][i])


def _registry_rows(env):
    with open(_store(env).root / "registry.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_registry(env, rows):
    with open(_store(env).root / "registry.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _snapshot(env):
    s = _store(env)
    return sorted(p.relative_to(s.root).as_posix() for p in s.root.rglob("*")), s.read_registry()


def _analysis_run_id(env, exp="official"):
    adir = _store(env).analysis_dir("official", exp, env["aids"][exp])
    return json.loads((adir / "analysis.json").read_text(encoding="utf-8"))["run_id"]


# ---------------------------------------------------------------- test 11: run completo
def test_full_official_run_publishes_with_official_provenance(full):
    rep = full["report"]
    assert (rep.stats_dir / "stats.json").is_file()
    doc = json.loads((rep.stats_dir / "stats.json").read_text(encoding="utf-8"))
    assert {i["kind"] for i in doc["components"]["inputs"]} == {"official"}
    store = _store(full)
    rows = store.read_registry()
    assert {r["kind"] for r in rows} == {"official"} and {r["dirty"] for r in rows} == {"false"}
    assert {r["stage"] for r in rows if r["status"] == "completed"} == {"fit", "analyze", "stats"}
    for p in (store.root / "fits").glob("*/meta.json"):
        assert json.loads(p.read_text(encoding="utf-8"))["created_by"]["kind"] == "official"


def test_registry_order_does_not_change_any_identity(full, tmp_path_factory):
    """Stesso run con gli esperimenti del registro in ordine inverso: stessi ``fit_key``, ``analysis_id`` e
    ``stats_id`` (il registro non entra in nessun hash)."""
    rev = _full_run(tmp_path_factory.mktemp("f10_full_rev") / "repo", reverse=True)
    regs = [frozen.load_registry(e["root"]) for e in (full, rev)]
    assert [e.name for e in regs[0].experiments] == list(reversed([e.name for e in regs[1].experiments]))
    assert rev["fit_keys"] == full["fit_keys"]
    assert rev["aids"] == full["aids"]
    assert rev["report"].stats_id == full["report"].stats_id


# ---------------------------------------------------------------- C2 e B: divieto di riuso in fit
def test_absent_fit_dir_is_a_new_task_and_resumes(work):
    """B, primo caso: ``fits/<key>`` assente → il compito è nuovo e si esegue; gli altri si riusano."""
    shutil.rmtree(_fit_dir(work))
    rep = _fit(work, work["exp"])
    assert rep.counts == {"fitted": 1, "skipped": len(work["fit_keys"]["official"]) - 1, "failed": 0}


@pytest.mark.parametrize("case", ["no_meta", "unreadable_meta", "not_a_mapping"])
def test_fit_dir_without_meta_or_unreadable_is_refused(work, case):
    """B, secondo caso: cartella presente senza ``meta.json``, o con ``meta.json`` illeggibile → rifiuto."""
    meta = _fit_dir(work) / "meta.json"
    if case == "no_meta":
        meta.unlink()
    elif case == "unreadable_meta":
        meta.write_text("{non json", encoding="utf-8")
    else:
        meta.write_text("[1, 2]", encoding="utf-8")
    before = _snapshot(work)
    match = {"no_meta": "senza meta.json", "unreadable_meta": "illeggibile", "not_a_mapping": "non è una mappa"}
    with pytest.raises(frozen.OfficialRefused, match=match[case]):
        _fit(work, work["exp"])
    assert _snapshot(work) == before and not _store(work).lock_path.exists()


@pytest.mark.parametrize("status", ["complete", "failed"])
@pytest.mark.parametrize("kind", ["exploratory", None])
def test_fit_produced_outside_official_runs_is_refused(work, status, kind):
    """C2: ``created_by.kind`` diverso da ``official`` (o assente), ``failed`` compresi → rifiuto con l'elenco."""
    path = _fit_dir(work) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["status"] = status
    if kind is None:
        del meta["created_by"]
    else:
        meta["created_by"]["kind"] = kind
    path.write_text(json.dumps(meta), encoding="utf-8")
    before = _snapshot(work)
    with pytest.raises(frozen.OfficialRefused, match="fuori dai run ufficiali") as exc:
        _fit(work, work["exp"])
    assert work["fit_keys"]["official"][0] in str(exc.value)
    assert _snapshot(work) == before


def test_failed_official_fit_is_redone(work):
    """Un fit official ``failed`` si rifà dentro i run official (meccanismo di ``write_fit``, D-70)."""
    d = _fit_dir(work)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    failed = {k: meta[k] for k in ("meta_format", "fit_payload", "fit_code_version", "machine", "dataset", "group",
                                   "data_version", "seed", "created_by", "fit_key", "provenance")}
    failed.update(status="failed", model={"name": meta["model"]["name"], "deterministic": True},
                  error={"type": "RuntimeError", "message": "iniettato", "phase": "fit", "traceback": ""},
                  timings={"total_seconds": 0.0})
    shutil.rmtree(d)
    d.mkdir()
    (d / "meta.json").write_text(json.dumps(failed), encoding="utf-8")
    rep = _fit(work, work["exp"])
    assert rep.counts["fitted"] == 1 and rep.counts["failed"] == 0
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["status"] == "complete"


def test_interrupted_official_fit_resumes(work, monkeypatch):
    """Ripresa dopo un'interruzione: i fit completati nel run interrotto si riusano, gli altri si eseguono."""
    for k in work["fit_keys"]["official"]:
        shutil.rmtree(_store(work).fit_dir(k))
    real, calls = fitmod.fit_one, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(fitmod, "fit_one", flaky)
    with pytest.raises(KeyboardInterrupt):
        _fit(work, work["exp"])
    assert _registry_rows(work)[-1]["status"] == "interrupted"
    monkeypatch.setattr(fitmod, "fit_one", real)
    rep = _fit(work, work["exp"])
    assert rep.counts == {"fitted": len(work["fit_keys"]["official"]) - 1, "skipped": 1, "failed": 0}


# ---------------------------------------------------------------- C3: analyze official legge solo fit official
@pytest.mark.parametrize("case", ["exploratory", "failed_exploratory", "no_meta"])
def test_official_analyze_refuses_fits_produced_outside_official_runs(work, case):
    path = _fit_dir(work) / "meta.json"
    if case == "no_meta":
        path.unlink()
    else:
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["created_by"]["kind"] = "exploratory"
        if case == "failed_exploratory":
            meta["status"] = "failed"
        path.write_text(json.dumps(meta), encoding="utf-8")
    before = _snapshot(work)
    with pytest.raises(frozen.OfficialRefused, match="analyze: kind: official non riusa"):
        _analyze(work, work["exp"])
    assert _snapshot(work) == before


def _make_exploratory(work):
    path = _fit_dir(work) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["created_by"]["kind"] = "exploratory"
    path.write_text(json.dumps(meta), encoding="utf-8")


def test_official_analyze_refuses_foreign_fits_before_taking_the_lock(work, monkeypatch):
    """C3, controllo prima del lock: il rifiuto arriva senza acquisire il lock."""
    _make_exploratory(work)

    def no_lock(self, run_id):
        raise AssertionError("lock acquisito prima del rifiuto")
    monkeypatch.setattr(Store, "lock", no_lock)
    with pytest.raises(frozen.OfficialRefused, match="analyze: kind: official non riusa"):
        _analyze(work, work["exp"])


def test_official_analyze_rereads_fits_under_the_lock(work, monkeypatch):
    """C3, controllo sotto il lock: un fit sostituito tra il controllo preliminare e il lock è rifiutato."""
    from contextlib import contextmanager
    real = Store.lock

    @contextmanager
    def racing(self, run_id):
        with real(self, run_id) as tok:
            _make_exploratory(work)                         # cambia dopo il controllo preliminare
            yield tok
    shutil.rmtree(_store(work).analysis_dir("official", "official", work["aids"]["official"]))   # oltre «già presente»
    monkeypatch.setattr(Store, "lock", racing)
    rows = _store(work).read_registry()
    with pytest.raises(frozen.OfficialRefused, match="analyze: kind: official non riusa"):
        _analyze(work, work["exp"])
    assert _store(work).read_registry() == rows


# ---------------------------------------------------------------- verifica A
def test_exploratory_analysis_copied_into_runs_official_is_refused_by_stats(work):
    """Un'analisi esplorativa con file identici salvo il kind (stesso ``analysis_id``: il kind non vi entra) copiata
    al posto di quella official: ``stats`` official la rifiuta dal ``kind`` registrato in ``analysis.json``."""
    root = work["root"]
    raw = cfgmod.merge_layers(cfgmod.load_yaml_strict(frozen.base_path(root)),
                              cfgmod.load_models_layer(frozen.models_dir(root)),
                              cfgmod.load_yaml_strict(work["exp"]))
    raw["experiment"]["kind"] = "exploratory"
    rep = an.run_analysis(raw, work["plan"], datasets_dir=work["datasets_dir"], repo_root=root,
                          allow_eval_machines=True)
    aid = work["aids"]["official"]
    assert rep.analysis_id == aid
    dest = _store(work).analysis_dir("official", "official", aid)
    shutil.rmtree(dest)
    shutil.copytree(rep.analysis_dir, dest)
    shutil.rmtree(_store(work).stats_dir(work["report"].stats_id))
    with pytest.raises(si.StatsInputError) as exc:
        _stats(work)
    assert "registra esperimento 'official' e kind 'exploratory'" in str(exc.value)


# ---------------------------------------------------------------- regola più severa sugli ingressi di stats official
def _alter_rows(work, fn):
    rid = _analysis_run_id(work)
    _write_registry(work, [r for r in (fn(dict(r)) if r["run_id"] == rid else r for r in _registry_rows(work))
                           if r is not None])


STRICT = {
    "missing_row": (lambda w: _alter_rows(w, lambda r: None), "nessuna riga del registro"),
    "not_completed": (lambda w: _alter_rows(w, lambda r: None if r["status"] == "completed" else r),
                      "nessuna riga 'completed'"),
    "dirty": (lambda w: _alter_rows(w, lambda r: dict(r, dirty="true")), "albero git modificato o non verificabile"),
    "dirty_unknown": (lambda w: _alter_rows(w, lambda r: dict(r, dirty="")), "albero git modificato o non verificabile"),
    "allow_eval": (lambda w: _edit_run_json(w, lambda d: dict(d, allow_eval_machines=True)), "allow_eval_machines"),
    "run_json_missing": (lambda w: _run_json(w).unlink(), "mancante o illeggibile"),
}


def _run_json(work):
    return _store(work).root / "runs" / "official" / "official" / _analysis_run_id(work) / "run.json"


def _edit_run_json(work, fn):
    p = _run_json(work)
    p.write_text(json.dumps(fn(json.loads(p.read_text(encoding="utf-8")))), encoding="utf-8")


@pytest.mark.parametrize("case", sorted(STRICT))
def test_official_stats_refuses_inputs_failing_the_stricter_registry_rule(work, case):
    shutil.rmtree(_store(work).stats_dir(work["report"].stats_id))
    alter, match = STRICT[case]
    alter(work)
    with pytest.raises(si.StatsInputError, match=match):
        _stats(work)
    assert not _store(work).stats_complete(work["report"].stats_id)


def test_official_stats_accepts_the_untouched_inputs(work):
    """Controllo positivo: senza alterazioni le stesse statistiche si ripubblicano con lo stesso id."""
    shutil.rmtree(_store(work).stats_dir(work["report"].stats_id))
    assert _stats(work).stats_id == work["report"].stats_id


# ---------------------------------------------------------------- albero modificato in stats al livello di begin_run
def test_begin_run_refuses_official_stats_with_a_modified_tree(work, monkeypatch, capsys):
    shutil.rmtree(_store(work).stats_dir(work["report"].stats_id))
    monkeypatch.setattr(frozen, "check_clean_tree", lambda root: None)    # controllo anticipato disattivato
    (work["root"] / "non_tracciato.txt").write_text("x\n", encoding="utf-8")
    rows = _store(work).read_registry()
    with pytest.raises(OfficialRunRefused, match="albero git modificato"):
        _stats(work)
    assert _store(work).read_registry() == rows and not _store(work).lock_path.exists()
    monkeypatch.setattr(cli, "REPO_ROOT", work["root"])
    args = ["stats", str(work["stats"]), "--input", str(work["exp"]), work["aids"]["official"],
            "--input", str(work["exp_tau0"]), work["aids"]["official_tau0"],
            "--datasets-dir", str(work["datasets_dir"])]
    assert cli.main(args) == 2
    assert "albero git modificato" in capsys.readouterr().err
