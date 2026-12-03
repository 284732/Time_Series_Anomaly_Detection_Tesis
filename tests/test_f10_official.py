"""
F10 passo 6b: sblocco di ``kind: official`` in ``fit``, ``analyze`` e ``stats`` e protezioni dei run ufficiali
(nota del 2026-12-02 su D-09, C5; piano F10, passo 6; decisioni dell'utente del 2026-12-03: P-a, P-b, P-c).

Ambiente: ``tests/fixtures/official.py`` (repository git sintetico, config e piani registrati e committati,
cartella corrente = ``repo_root``). Ogni rifiuto avviene prima di ogni scrittura: nessuno store creato, nessuna riga
di registro, nessun lock lasciato. Coperti (numerazione del piano del passo 6):
  1–2. registro assente, non completo, hash della config, del piano di analisi e del piano statistico diversi;
  3. macchine dev e dataset senza ``split_file`` (P-c);
  4. ``stats`` official con ``machine_role: dev``;
  5. ``--allow-eval-machines`` con official (API e CLI);
  6. percorsi assoluti, con lettera di unità o con ``..`` (P-a) e cartella corrente diversa da ``repo_root`` (P-b);
  7. appaiamento AE / ``*_untrained`` (D-69);
  9. albero git modificato in ``fit`` e ``analyze`` (``stats``: passo 6c, serve un'analisi official);
  10. gli esperimenti esplorativi non leggono il registro.
Inoltre: una sola radice anche negli stadi (config caricata da ``repo_root``), mappatura della CLI dei rifiuti di
``begin_run`` sul codice 2, e un run official minimo ``fit`` → ``analyze`` come controllo positivo.
"""

import json
from pathlib import Path

import pytest

from src import cli
from src.pipeline import analyze as an
from src.pipeline import fit as fitmod
from src.pipeline.store import OfficialRunRefused, Store
from src.stats import inputs as si
from src.stats import plan as sp
from src.stats import run as rn
from src.utils import frozen
from tests import test_f7_plan as tp
from tests.fixtures import official as of

STORE = "store"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    env = of.build_repo(tmp_path / "repo")
    monkeypatch.chdir(env["root"])
    return env


def _repo(tmp_path, monkeypatch, **kw):
    env = of.build_repo(tmp_path / "repo", **kw)
    monkeypatch.chdir(env["root"])
    return env


def fit(env, exp=None, **kw):
    return fitmod.run_fit(exp or env["exp"], datasets_dir=env["datasets_dir"], repo_root=env["root"], **kw)


def analyze(env, exp=None, plan=None, **kw):
    return an.run_analysis(exp or env["exp"], plan or env["plan"], datasets_dir=env["datasets_dir"],
                           repo_root=env["root"], **kw)


def stats(env, inputs=None, plan=None):
    inputs = inputs or [(env["exp"], "0" * 12), (env["exp_tau0"], "1" * 12)]
    return rn.run_stats(plan or env["stats"], inputs, datasets_dir=env["datasets_dir"], repo_root=env["root"])


def _state(env):
    store = Store(env["root"] / STORE)
    if not store.root.exists():
        return None
    files = sorted(p.relative_to(store.root).as_posix() for p in store.root.rglob("*"))
    return files, store.read_registry()


def refused(env, call, err, match):
    """``call`` rifiutato con ``err`` / ``match`` senza alcuna scrittura nello store."""
    before = _state(env)
    with pytest.raises(err, match=match):
        call()
    assert _state(env) == before
    assert not (env["root"] / STORE / ".lock").exists()


STAGES = {"fit": lambda env: fit(env), "analyze": lambda env: analyze(env), "stats": lambda env: stats(env)}


# ---------------------------------------------------------------- 1–2. registro
@pytest.mark.parametrize("stage", sorted(STAGES))
def test_missing_registry_refuses_every_official_stage(tmp_path, monkeypatch, stage):
    env = _repo(tmp_path, monkeypatch, register=False)
    refused(env, lambda: STAGES[stage](env), frozen.FrozenError, "assente")


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_incomplete_registry_refuses_every_official_stage(tmp_path, monkeypatch, stage):
    env = _repo(tmp_path, monkeypatch, complete=False)
    refused(env, lambda: STAGES[stage](env), frozen.FrozenError, "non completo")


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_config_changed_and_committed_without_updating_the_registry_is_refused(repo, stage):
    raw = of.experiment("official", 0.02)
    raw["experiment"]["seeds"] = [42, 43]
    of.write_yaml(repo["exp"], raw)
    of.commit(repo["root"], "config modificata")
    refused(repo, lambda: STAGES[stage](repo), frozen.FrozenError, "config_sha256")


def test_analysis_plan_in_use_different_from_the_registered_one_is_refused(repo):
    other = dict(of.PLAN, thresholds=dict(of.PLAN["thresholds"], static_pct=[99.0]))
    refused(repo, lambda: analyze(repo, plan=other), frozen.FrozenError, "plan_sha256")


def test_stats_plan_in_use_different_from_the_registered_one_is_refused(repo):
    raw = of.stats_plan(of.config_hashes(repo["root"]))
    raw["rq2"]["delta"] = 0.04
    refused(repo, lambda: stats(repo, plan=raw), frozen.FrozenError, "stats_plan_sha256")


def test_unregistered_experiment_is_refused_in_fit_and_stats(repo):
    raw = of.experiment("altro", 0.02)
    path = repo["root"] / "configs" / "experiments" / "altro.yaml"
    of.write_yaml(path, raw)
    of.commit(repo["root"], "esperimento non registrato")
    refused(repo, lambda: fit(repo, exp=path), frozen.FrozenError, "non registrato")
    refused(repo, lambda: stats(repo, inputs=[(path, "0" * 12), (repo["exp_tau0"], "1" * 12)]),
            frozen.FrozenError, "non registrato")


def test_official_config_given_as_a_mapping_is_refused(repo):
    spec = of.as_mapping(of.experiment("official", 0.02))
    refused(repo, lambda: fit(repo, exp=spec), frozen.OfficialRefused, "file YAML")
    refused(repo, lambda: analyze(repo, exp=spec), frozen.OfficialRefused, "file YAML")
    refused(repo, lambda: stats(repo, inputs=[(spec, "0" * 12), (repo["exp_tau0"], "1" * 12)]),
            frozen.OfficialRefused, "file YAML")


# ---------------------------------------------------------------- una sola radice negli stadi
def test_stage_config_is_loaded_from_repo_root(repo):
    """La config dello stadio eredita ``base.yaml`` di ``repo_root`` (patience 11), non quello del codice (10)."""
    cfg = frozen.stage_config(repo["exp"], repo["root"])
    assert cfg.training.patience == 11
    expl = of.as_mapping(of.experiment("x", 0.0), kind="exploratory")
    assert frozen.stage_config(expl, repo["root"]).training.patience == 10          # esplorativo: invariato


def test_stats_loads_input_configs_from_repo_root(repo):
    """Con il caricatore da ``repo_root`` le config degli ingressi hanno lo hash dichiarato: l'unico errore è
    l'analisi non pubblicata (con la base del codice comparirebbe anche ``config_sha256`` diverso)."""
    with pytest.raises(si.StatsInputError) as exc:
        stats(repo)
    msg = str(exc.value)
    assert "non pubblicata" in msg and "config_sha256" not in msg


# ---------------------------------------------------------------- 3. macchine
@pytest.mark.parametrize("stage", ["fit", "analyze"])
@pytest.mark.parametrize("machines", [[of.DEV], [of.DEV, of.EVAL]], ids=["dev", "mista"])
def test_dev_machines_are_refused_in_official_runs(tmp_path, monkeypatch, stage, machines):
    env = _repo(tmp_path, monkeypatch, machines=machines)
    refused(env, lambda: STAGES[stage](env), frozen.OfficialRefused, "macchine di sviluppo")


def test_dataset_without_split_file_is_refused_in_official_fit(tmp_path, monkeypatch):
    env = _repo(tmp_path, monkeypatch, nosplit=True)
    refused(env, lambda: fit(env), frozen.OfficialRefused, "P-c")
    refused(env, lambda: analyze(env), an.AnalysisRefused, "split_file")      # già rifiutato (D-72 C11)


def test_non_eval_refusal_lists_roles():
    roles = {"a": "eval", "b": "dev", "c": None}
    assert frozen.non_eval_refusal("fit", ["a"], roles.get) is None
    msg = frozen.non_eval_refusal("fit", ["a", "b", "c"], roles.get)
    assert "['b']" in msg and "['c']" in msg and "'a'" not in msg


# ---------------------------------------------------------------- 4. stats: machine_role eval obbligatorio
def test_official_stats_plan_requires_machine_role_eval():
    p = tp._official()
    sp.validate_stats_plan(p)
    p["stats"]["machine_role"] = "dev"
    p["rq2"] = p["rq3"] = None
    with pytest.raises(sp.ConfigError, match="machine_role"):
        sp.validate_stats_plan(p)
    q = tp._plan()                                    # esplorativo: dev resta ammesso (senza rq2 e rq3)
    q["stats"]["machine_role"] = "dev"
    q["rq2"] = q["rq3"] = None
    sp.validate_stats_plan(q)


# ---------------------------------------------------------------- 5. --allow-eval-machines
@pytest.mark.parametrize("stage", ["fit", "analyze"])
def test_allow_eval_machines_flag_is_refused_with_official(repo, stage):
    call = (lambda: fit(repo, allow_eval_machines=True)) if stage == "fit" else \
        (lambda: analyze(repo, allow_eval_machines=True))
    refused(repo, call, frozen.OfficialRefused, "--allow-eval-machines")


@pytest.mark.parametrize("stage", ["fit", "analyze"])
def test_allow_eval_machines_flag_with_official_gives_exit_code_2(repo, monkeypatch, capsys, stage):
    monkeypatch.setattr(cli, "REPO_ROOT", repo["root"])
    args = [stage, str(repo["exp"])] + ([str(repo["plan"])] if stage == "analyze" else []) + \
        ["--datasets-dir", str(repo["datasets_dir"]), "--allow-eval-machines"]
    before = _state(repo)
    assert cli.main(args) == 2
    assert "--allow-eval-machines" in capsys.readouterr().err
    assert _state(repo) == before


# ---------------------------------------------------------------- 6. percorsi e cartella corrente
BAD_PATHS = ["C:/assoluto/store", "C:relativo_a_unita", "/radice/store", "../fuori/store", "dentro/../../fuori"]


@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("field", ["store_root", "data_dir"])
@pytest.mark.parametrize("value", BAD_PATHS)
def test_absolute_or_escaping_paths_are_refused(tmp_path, monkeypatch, stage, field, value):
    kw = {"store_root": value} if field == "store_root" else {"data_dir": value}
    env = _repo(tmp_path, monkeypatch, **kw)
    with pytest.raises(frozen.OfficialRefused, match="P-a"):
        STAGES[stage](env)
    assert not (env["root"] / STORE).exists()


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_current_directory_other_than_repo_root_is_refused(repo, monkeypatch, tmp_path, stage):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(frozen.OfficialRefused, match="P-b"):
        STAGES[stage](repo)
    assert not (tmp_path / STORE).exists() and not (repo["root"] / STORE).exists()


# ---------------------------------------------------------------- 7. appaiamento AE / *_untrained
@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("models", [("conv_autoencoder",), ("conv_autoencoder_untrained",)],
                         ids=["ae_senza_untrained", "untrained_senza_ae"])
def test_ae_and_untrained_must_be_paired_in_official_runs(tmp_path, monkeypatch, stage, models):
    env = _repo(tmp_path, monkeypatch, run_models=("input_norm",) + models)
    refused(env, lambda: STAGES[stage](env), frozen.OfficialRefused, "D-69")


def test_paired_ae_and_untrained_pass_the_config_checks(tmp_path, monkeypatch):
    env = _repo(tmp_path, monkeypatch, run_models=("input_norm", "conv_autoencoder", "conv_autoencoder_untrained"))
    frozen.check_official_config(frozen.stage_config(env["exp"], env["root"]), env["root"])


# ---------------------------------------------------------------- 9. albero git modificato; run minimo
def test_official_fit_then_analyze_run_and_record_kind_official(repo):
    rep = fit(repo)
    assert rep.counts == {"fitted": 1, "skipped": 0, "failed": 0}
    store = Store(repo["root"] / STORE)
    meta = json.loads(next((store.root / "fits").glob("*/meta.json")).read_text(encoding="utf-8"))
    assert meta["created_by"]["kind"] == "official" and "allow_eval_machines" not in meta["created_by"]
    res = analyze(repo)
    assert res.analysis_dir.parent.parent.parent.name == "official"
    rows = store.read_registry()
    assert {r["kind"] for r in rows} == {"official"} and {r["dirty"] for r in rows} == {"false"}


@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("change", ["untracked", "modified"])
def test_modified_git_tree_refuses_every_official_stage_before_any_write(repo, stage, change):
    """Controllo anticipato (prima di leggere i dati e di creare lo store con il lock), in tutti e tre gli stadi."""
    if stage == "analyze":
        fit(repo)                                           # fit official con albero pulito
    if change == "untracked":
        (repo["root"] / "non_tracciato.txt").write_text("x\n", encoding="utf-8")
    else:
        (repo["root"] / "tracked.txt").write_text("v2\n", encoding="utf-8")
    refused(repo, lambda: STAGES[stage](repo), frozen.OfficialRefused, "albero git modificato")


@pytest.mark.parametrize("stage", ["fit", "analyze"])
def test_begin_run_still_refuses_a_tree_modified_after_the_preflight(repo, monkeypatch, capsys, stage):
    """Secondo controllo sotto il lock (``Store.begin_run``), mappato sul codice 2 dalla CLI. Il controllo anticipato
    è disattivato per simulare un albero modificato dopo il controllo preliminare. ``stats``: passo 6c (serve
    un'analisi official per arrivare a ``begin_run``)."""
    if stage == "analyze":
        fit(repo)
    rows_before = Store(repo["root"] / STORE).read_registry() if stage == "analyze" else []
    monkeypatch.setattr(frozen, "check_clean_tree", lambda root: None)
    (repo["root"] / "non_tracciato.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(OfficialRunRefused, match="albero git modificato"):
        STAGES[stage](repo)
    store = Store(repo["root"] / STORE)
    assert store.read_registry() == rows_before and not store.lock_path.exists()
    monkeypatch.setattr(cli, "REPO_ROOT", repo["root"])
    args = [stage, str(repo["exp"])] + ([str(repo["plan"])] if stage == "analyze" else []) + \
        ["--datasets-dir", str(repo["datasets_dir"])]
    assert cli.main(args) == 2
    assert "albero git modificato" in capsys.readouterr().err


# ---------------------------------------------------------------- 10. esplorativi senza registro
def test_exploratory_runs_never_read_the_registry(repo, monkeypatch):
    """Registro malformato in ``repo_root`` e funzioni del registro che falliscono se chiamate: ``fit`` e ``analyze``
    esplorativi funzionano come prima (``stats`` esplorativo: ``tests/test_f7_run.py``)."""
    frozen.registry_path(repo["root"]).write_text("non: [valido\n", encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("registro letto da un run esplorativo")
    for name in ("load_registry", "verify", "verify_files", "check_experiment", "check_analysis_plan",
                 "check_official_config", "check_official_start", "load_experiment"):
        monkeypatch.setattr(frozen, name, boom)
    spec = of.as_mapping(of.experiment("esplorativo", 0.02, machines=(of.DEV,),
                                       store_root=str(repo["root"] / "store_expl")), kind="exploratory")
    assert fit(repo, exp=spec).counts["fitted"] == 1
    assert analyze(repo, exp=spec, plan=dict(of.PLAN)).analysis_id
