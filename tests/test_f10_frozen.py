"""
F10 passo 6a: registro dei file congelati (``configs/frozen/registry.yaml``, ``src/utils/frozen.py``; nota del
2026-12-02 su D-09, C5).

Repository sintetico in ``tmp_path`` con la propria copia di ``configs/base.yaml`` e ``configs/models``, due
esperimenti ``official`` / ``official_tau0`` (da una config di tuning; ``training`` e i parametri di ``pca`` ereditati
da ``base.yaml`` e da ``configs/models/pca.yaml``, così le due sorgenti entrano nello hash), un piano di analisi e un
piano statistico; nessun dato letto, nessun fit. Una sola radice: tutto si risolve da ``repo_root`` (6a-bis). Coperti: registro reale (dal passo 9c impronta del codice uguale a HEAD e config_sha256 coerenti; dal passo 9d
piano di analisi coerente e accettato dal controllo di analyze; dal passo 9e completo, verify superato e piano
statistico accettato dal controllo di stats; con prove di difetto), registro assente, non completo, malformato, hash diversi
per ogni tipo di file, incoerenza tra ``inputs`` del piano statistico e registro, controlli propri degli stadi,
nessun import di torch, registro fuori dai moduli che calcolano le identità.
"""

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.stats import plan as sp
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from tests import test_f7_plan as tp
from tests.fixtures.code_freeze import add_code, code_block
from tests.fixtures.git_repo import make_repo

ROOT = Path(__file__).resolve().parents[1]
SRC_EXPERIMENT = ROOT / "configs" / "experiments" / "tuning" / "slot_1.yaml"
SRC_ANALYSIS = ROOT / "configs" / "analysis" / "tuning.yaml"
EXP_CFG = {"official": "configs/experiments/official/official.yaml",
           "official_tau0": "configs/experiments/official/official_tau0.yaml"}
ANALYSIS = "configs/analysis/official.yaml"
STATS = "configs/stats/official.yaml"


def _write_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _experiment(name: str, min_range: float) -> dict:
    raw = cfgmod.load_yaml_strict(SRC_EXPERIMENT)
    raw["experiment"] = {"name": name, "kind": "official", "seeds": [42, 43, 44, 45, 46]}
    raw["preprocessing"]["min_range"] = min_range
    del raw["training"]                       # da base.yaml di repo_root
    del raw["models"]["pca"]                  # da configs/models/pca.yaml di repo_root
    return raw


def _stats_plan(registered: dict) -> dict:
    """Piano d'esempio di F7 in forma official, con gli esperimenti del repository sintetico."""
    text = json.dumps(tp._official()).replace(tp.EXP_P, "official").replace(tp.EXP_S, "official_tau0")
    plan = json.loads(text)
    plan["inputs"] = [{"experiment": n, "config_sha256": c, "plan_sha256": p} for n, (c, p) in registered.items()]
    return plan


def _hashes(root: Path) -> dict:
    out = {}
    for name, rel in EXP_CFG.items():
        out[name] = (cfgmod.config_sha256(frozen.load_experiment(root, root / rel)),
                     ap.plan_sha256(ap.load_analysis_plan(root / ANALYSIS)))
    return out


def _registry(root: Path, complete: bool = True) -> dict:
    h = _hashes(root)
    return {"format": 2, "complete": complete, "code": code_block(root),
            "experiments": [{"name": n, "config": EXP_CFG[n], "config_sha256": c, "analysis_plan": ANALYSIS,
                             "plan_sha256": p} for n, (c, p) in h.items()],
            "stats_plan": {"path": STATS,
                           "stats_plan_sha256": sp.stats_plan_sha256(sp.load_stats_plan(root / STATS))}}


@pytest.fixture
def repo(tmp_path):
    """Repository sintetico con i file congelati e un registro completo e coerente."""
    root = make_repo(tmp_path / "repo")
    add_code(root)                               # impronta del codice in HEAD (passo 9a)
    (root / "configs" / "models").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "configs" / "base.yaml", frozen.base_path(root))
    for f in (ROOT / "configs" / "models").glob("*.yaml"):
        shutil.copyfile(f, frozen.models_dir(root) / f.name)
    _write_yaml(root / EXP_CFG["official"], _experiment("official", 0.02))
    _write_yaml(root / EXP_CFG["official_tau0"], _experiment("official_tau0", 0.0))
    _write_yaml(root / ANALYSIS, cfgmod.load_yaml_strict(SRC_ANALYSIS))
    _write_yaml(root / STATS, _stats_plan(_hashes(root)))
    _write_yaml(frozen.registry_path(root), _registry(root))
    return root


def _set_registry(root: Path, data) -> None:
    _write_yaml(frozen.registry_path(root), data)


# ---------------------------------------------------------------- registro reale (completo dal passo 9e)
def test_real_registry_is_complete_and_verify_passes():
    """Dal passo 9e (deviazione dichiarata: fino a 9d si attendeva il rifiuto «non completo») il registro reale è
    completo e ``verify`` passa: file registrati, inputs del piano statistico, impronta e copia di lavoro di src/."""
    reg = frozen.load_registry(ROOT)
    assert reg.complete is True and reg.stats_plan is not None and reg.code is not None
    assert cfgmod.load_yaml_strict(frozen.registry_path(ROOT))["format"] == 2      # passo 9a
    frozen.verify_files(ROOT, reg)
    assert frozen.verify(ROOT) == reg


def _verify_with(monkeypatch, reg):
    """``verify(ROOT)`` con il registro ``reg`` al posto di quello letto dal file (solo in memoria)."""
    monkeypatch.setattr(frozen, "load_registry", lambda root: reg)
    return frozen.verify(ROOT)


def test_defect_real_registry_not_complete_is_refused(monkeypatch):
    """Prova di difetto del controllo positivo: lo stesso registro con complete=False è rifiutato come non completo."""
    import dataclasses
    reg = frozen.load_registry(ROOT)
    with pytest.raises(frozen.FrozenError, match="non completo"):
        _verify_with(monkeypatch, dataclasses.replace(reg, complete=False))


def test_defect_real_registry_stats_plan_sha_differs(monkeypatch):
    import dataclasses
    reg = frozen.load_registry(ROOT)
    s = reg.stats_plan
    alt = dataclasses.replace(reg, stats_plan=dataclasses.replace(
        s, stats_plan_sha256=_last_digit_changed(s.stats_plan_sha256)))
    with pytest.raises(frozen.FrozenError, match="stats_plan_sha256"):
        _verify_with(monkeypatch, alt)


def test_defect_real_registry_inputs_differ(monkeypatch):
    """Registro con il solo esperimento official: gli inputs del piano statistico ne dichiarano due (D-73 P6)."""
    import dataclasses
    reg = frozen.load_registry(ROOT)
    with pytest.raises(frozen.FrozenError, match="D-73 P6"):
        _verify_with(monkeypatch, dataclasses.replace(reg, experiments=reg.experiments[:1]))


def test_defect_real_registry_complete_without_code(tmp_path):
    """complete: true senza blocco code: lo rifiuta load_registry (dal file: un dataclass in memoria non passa da
    parse_registry)."""
    raw = cfgmod.load_yaml_strict(frozen.registry_path(ROOT))
    assert raw["complete"] is True
    raw["code"] = None
    _set_registry(tmp_path, raw)
    with pytest.raises(frozen.FrozenError, match="blocco code"):
        frozen.load_registry(tmp_path)


def test_real_registry_stats_plan_passes_the_stats_check():
    """Il piano statistico ufficiale supera ``check_stats_plan``, il controllo di ``stats`` official."""
    reg = frozen.load_registry(ROOT)
    plan = sp.load_stats_plan(ROOT / STATS)
    s = frozen.check_stats_plan(reg, plan, ROOT)
    assert (s.path, s.stats_plan_sha256) == (STATS, sp.stats_plan_sha256(plan))


def test_defect_real_registry_stats_plan_differs_from_the_plan_in_use():
    """Prova di difetto del controllo di stats: piano in uso diverso in un solo valore (n_boot)."""
    reg = frozen.load_registry(ROOT)
    raw = cfgmod.load_yaml_strict(ROOT / STATS)
    raw["rq2"]["ci"]["n_boot"] += 1
    plan = sp.validate_stats_plan(raw)
    with pytest.raises(frozen.FrozenError, match="stats_plan_sha256"):
        frozen.check_stats_plan(reg, plan, ROOT)


# ---------------------------------------------------------------- registro reale dal passo 9c
def test_real_registry_code_equals_head():
    """Dopo 9c nessun commit sotto src/ né nei CODE_FILES: l'impronta registrata è quella di HEAD."""
    reg = frozen.load_registry(ROOT)
    assert reg.code is not None
    assert frozen.code_differences(ROOT, reg.code) == []


@pytest.mark.parametrize("field", ["src_tree", "configs/tuning/grid.yaml"])
def test_defect_real_registry_code_differs(field):
    code = frozen.load_registry(ROOT).code
    if field == "src_tree":
        alt = frozen.FrozenCode(src_tree="0" * 40, files=code.files)
    else:
        alt = frozen.FrozenCode(code.src_tree, tuple((f, "0" * 40 if f == field else i) for f, i in code.files))
    diff = frozen.code_differences(ROOT, alt)
    assert len(diff) == 1 and diff[0].startswith(f"code.{'src_tree' if field == 'src_tree' else 'files[' + field}")


def _last_digit_changed(sha: str) -> str:
    return sha[:-1] + ("0" if sha[-1] != "0" else "1")


def test_defect_real_registry_config_sha_differs():
    """Una sola alterazione: config_sha256 della prima voce (il piano registrato dal passo 9d resta)."""
    import dataclasses
    reg = frozen.load_registry(ROOT)
    e = reg.experiments[0]
    alt = dataclasses.replace(reg, experiments=(dataclasses.replace(e, config_sha256=_last_digit_changed(
        e.config_sha256)),) + reg.experiments[1:])
    with pytest.raises(frozen.FrozenError, match="config_sha256"):
        frozen.verify_files(ROOT, alt)


# ---------------------------------------------------------------- registro reale dal passo 9d
def test_real_registry_plan_passes_the_analyze_check():
    """Dopo 9d: per entrambi gli esperimenti il piano ufficiale supera ``check_analysis_plan``, il controllo che
    ``analyze`` official fa prima di leggere dati (``src/pipeline/analyze.py::_preflight``)."""
    reg = frozen.load_registry(ROOT)
    plan = ap.load_analysis_plan(ROOT / ANALYSIS)
    for name, rel in EXP_CFG.items():
        cfg = frozen.load_experiment(ROOT, ROOT / rel)
        e = frozen.check_analysis_plan(reg, cfg, plan, ROOT)
        assert (e.name, e.analysis_plan, e.plan_sha256) == (name, ANALYSIS, ap.plan_sha256(plan))


def test_defect_real_registry_plan_differs_from_the_plan_in_use():
    """Prova di difetto del controllo di analyze: piano in uso diverso in un solo valore (static_pct senza 99.5)."""
    reg = frozen.load_registry(ROOT)
    raw = cfgmod.load_yaml_strict(ROOT / ANALYSIS)
    raw["thresholds"]["static_pct"] = [p for p in raw["thresholds"]["static_pct"] if p != 99.5]
    plan = ap.validate_plan(raw)
    for rel in EXP_CFG.values():
        cfg = frozen.load_experiment(ROOT, ROOT / rel)
        with pytest.raises(frozen.FrozenError, match="plan_sha256"):
            frozen.check_analysis_plan(reg, cfg, plan, ROOT)


def test_defect_real_registry_plan_sha_differs():
    """Prova di difetto di verify_files sul piano: plan_sha256 della seconda voce con l'ultima cifra cambiata."""
    import dataclasses
    reg = frozen.load_registry(ROOT)
    e = reg.experiments[1]
    assert e.plan_sha256 is not None
    alt = dataclasses.replace(reg, experiments=reg.experiments[:1] + (dataclasses.replace(e, plan_sha256=(
        _last_digit_changed(e.plan_sha256))),))
    with pytest.raises(frozen.FrozenError, match="plan_sha256"):
        frozen.verify_files(ROOT, alt)


def test_frozen_error_is_a_config_error_and_maps_to_exit_code_2():
    from src import cli
    from src.utils.schema import ConfigError
    assert issubclass(frozen.FrozenError, ConfigError)
    assert ConfigError in cli.INVALID_ERRORS and ConfigError in cli.STATS_INVALID


# ---------------------------------------------------------------- registro assente, non completo, valido
def test_consistent_complete_registry_is_accepted(repo):
    reg = frozen.verify(repo)
    assert [e.name for e in reg.experiments] == ["official", "official_tau0"]
    cfg = frozen.load_experiment(repo, repo / EXP_CFG["official"])
    assert frozen.check_experiment(reg, cfg, repo).config == EXP_CFG["official"]
    assert frozen.check_analysis_plan(reg, cfg, ap.load_analysis_plan(repo / ANALYSIS), repo).name == "official"
    assert frozen.check_stats_plan(reg, sp.load_stats_plan(repo / STATS), repo).path == STATS


def test_missing_registry_is_refused(repo):
    frozen.registry_path(repo).unlink()
    with pytest.raises(frozen.FrozenError, match="assente"):
        frozen.verify(repo)


def test_incomplete_registry_is_refused(repo):
    reg = _registry(repo, complete=False)
    _set_registry(repo, reg)
    frozen.verify_files(repo, frozen.load_registry(repo))          # coerente, ma non completo
    with pytest.raises(frozen.FrozenError, match="non completo"):
        frozen.verify(repo)


def test_empty_registry_written_at_step_6_parses():
    reg = frozen.parse_registry({"format": 2, "complete": False, "code": None, "experiments": [], "stats_plan": None})
    assert reg.experiments == () and reg.stats_plan is None


# ---------------------------------------------------------------- registro malformato
def _mut(path, value):
    def f(d):
        target = d
        for k in path[:-1]:
            target = target[k]
        if value is _DEL:
            del target[path[-1]]
        else:
            target[path[-1]] = value
    return f


_DEL = object()
MALFORMED = {
    "unknown_top_key": _mut(("extra",), 1),
    "missing_top_key": _mut(("stats_plan",), _DEL),
    "format_1": _mut(("format",), 1),
    "format_3": _mut(("format",), 3),
    "format_bool": _mut(("format",), True),
    "complete_str": _mut(("complete",), "true"),
    "experiments_not_list": _mut(("experiments",), {}),
    "unknown_experiment_key": _mut(("experiments", 0, "seed"), 42),
    "missing_experiment_key": _mut(("experiments", 0, "plan_sha256"), _DEL),
    "sha_short": _mut(("experiments", 0, "config_sha256"), "a" * 63),
    "sha_upper": _mut(("experiments", 0, "config_sha256"), "A" * 64),
    "abs_posix": _mut(("experiments", 0, "config"), "/configs/x.yaml"),
    "abs_drive": _mut(("experiments", 0, "config"), "C:/configs/x.yaml"),
    "drive_relative": _mut(("experiments", 0, "config"), "C:configs/x.yaml"),
    "backslash": _mut(("experiments", 0, "config"), "configs\\x.yaml"),
    "dotdot": _mut(("experiments", 0, "config"), "configs/../x.yaml"),
    "not_normalized": _mut(("experiments", 0, "config"), "configs//x.yaml"),
    "bad_name": _mut(("experiments", 0, "name"), "a/b"),
    "duplicate_name": _mut(("experiments", 1, "name"), "official"),
    "duplicate_config": _mut(("experiments", 1, "config"), EXP_CFG["official"]),
    "plan_path_without_sha": _mut(("experiments", 0, "plan_sha256"), None),
    "stats_plan_before_analysis_plans": lambda d: d["experiments"][0].update(analysis_plan=None, plan_sha256=None),
    "complete_without_stats_plan": _mut(("stats_plan",), None),
    "stats_plan_unknown_key": _mut(("stats_plan", "extra"), 1),
    "stats_plan_bad_sha": _mut(("stats_plan", "stats_plan_sha256"), "x"),
    "same_file_two_roles": _mut(("stats_plan", "path"), ANALYSIS),
    "config_as_analysis_plan": _mut(("experiments", 1, "analysis_plan"), EXP_CFG["official"]),
    "complete_with_null_plan": lambda d: d["experiments"][1].update(analysis_plan=None, plan_sha256=None),
    "complete_without_experiments": _mut(("experiments",), []),
}


def test_same_analysis_plan_for_two_experiments_is_allowed(repo):
    reg = frozen.parse_registry(_registry(repo))
    assert {e.analysis_plan for e in reg.experiments} == {ANALYSIS}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_registry_is_refused(repo, case):
    reg = _registry(repo)
    frozen.parse_registry(copy.deepcopy(reg))                      # controllo: la base è valida
    MALFORMED[case](reg)
    with pytest.raises(frozen.FrozenError):                        # già nella validazione pura
        frozen.parse_registry(copy.deepcopy(reg))
    _set_registry(repo, reg)
    with pytest.raises(frozen.FrozenError):
        frozen.verify(repo)


def test_registry_with_duplicate_yaml_key_or_not_a_mapping_is_refused(repo):
    path = frozen.registry_path(repo)
    path.write_text("format: 2\nformat: 2\ncomplete: true\ncode: null\nexperiments: []\nstats_plan: null\n",
                    encoding="utf-8")
    with pytest.raises(frozen.FrozenError, match="duplicata"):
        frozen.verify(repo)
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(frozen.FrozenError, match="mappa"):
        frozen.verify(repo)


# ---------------------------------------------------------------- hash diversi e incoerenze
def _edit_yaml(path: Path, fn) -> None:
    data = cfgmod.load_yaml_strict(path)
    fn(data)
    _write_yaml(path, data)


@pytest.mark.parametrize("what", ["config", "config_tau0", "analysis_plan", "stats_plan"])
def test_registered_file_changed_after_freezing_is_refused(repo, what):
    if what == "config":
        _edit_yaml(repo / EXP_CFG["official"], lambda d: d["experiment"].__setitem__("seeds", [42, 43, 44, 45]))
    elif what == "config_tau0":
        _edit_yaml(repo / EXP_CFG["official_tau0"], lambda d: d["preprocessing"].__setitem__("min_range", 0.01))
    elif what == "analysis_plan":
        _edit_yaml(repo / ANALYSIS, lambda d: d.__setitem__("ts_aggs", ["last", "mean"]))
    else:
        _edit_yaml(repo / STATS, lambda d: d["rq2"].__setitem__("delta", 0.04))
    with pytest.raises(frozen.FrozenError, match="incoerente"):
        frozen.verify(repo)


def test_comments_and_yaml_format_do_not_change_the_registered_hash(repo):
    path = repo / EXP_CFG["official"]
    data = cfgmod.load_yaml_strict(path)
    path.write_text("# commento\n" + yaml.safe_dump(data, sort_keys=True, default_flow_style=True), encoding="utf-8")
    frozen.verify(repo)


def test_registered_file_missing_is_refused(repo):
    (repo / ANALYSIS).unlink()
    with pytest.raises(frozen.FrozenError, match="non caricabile"):
        frozen.verify(repo)


def test_registered_config_with_other_name_or_kind_is_refused(repo):
    _edit_yaml(repo / EXP_CFG["official"], lambda d: d["experiment"].__setitem__("kind", "exploratory"))
    reg = _registry(repo)                                          # hash aggiornato: resta il kind
    _set_registry(repo, reg)
    with pytest.raises(frozen.FrozenError, match="experiment.kind"):
        frozen.verify(repo)
    _edit_yaml(repo / EXP_CFG["official"], lambda d: d["experiment"].update(kind="official", name="altro"))
    _set_registry(repo, _registry(repo))
    with pytest.raises(frozen.FrozenError, match="experiment.name"):
        frozen.verify(repo)


def test_exploratory_stats_plan_is_refused(repo):
    _edit_yaml(repo / STATS, lambda d: d["stats"].__setitem__("kind", "exploratory"))
    _set_registry(repo, _registry(repo))
    with pytest.raises(frozen.FrozenError, match="stats.kind"):
        frozen.verify(repo)


@pytest.mark.parametrize("case", ["config_hash", "plan_hash", "missing_experiment"])
def test_stats_plan_inputs_must_equal_registered_experiments(repo, case):
    h = _hashes(repo)
    if case == "config_hash":
        h["official"] = ("e" * 64, h["official"][1])
    elif case == "plan_hash":
        h["official_tau0"] = (h["official_tau0"][0], "e" * 64)
    else:
        del h["official_tau0"]
    plan = _stats_plan(h)
    if case == "missing_experiment":                               # livello di preproc tolto per restare valido
        plan["rq1b"]["blocks"][0]["factors"]["preproc"] = ["official"]
    _write_yaml(repo / STATS, plan)
    _set_registry(repo, _registry(repo))
    with pytest.raises(frozen.FrozenError, match="inputs"):
        frozen.verify(repo)


# ---------------------------------------------------------------- controlli propri degli stadi
def test_stage_checks_refuse_unregistered_or_different_files(repo):
    reg = frozen.verify(repo)
    cfg = frozen.load_experiment(repo, repo / EXP_CFG["official"])
    other = copy.deepcopy(cfgmod.load_yaml_strict(repo / EXP_CFG["official"]))
    other["experiment"]["seeds"] = [42]
    _write_yaml(repo / "other.yaml", other)
    with pytest.raises(frozen.FrozenError, match="config_sha256"):
        frozen.check_experiment(reg, frozen.load_experiment(repo, repo / "other.yaml"), repo)
    renamed = copy.deepcopy(other)
    renamed["experiment"]["name"] = "non_registrato"
    _write_yaml(repo / "renamed.yaml", renamed)
    with pytest.raises(frozen.FrozenError, match="non registrato"):
        frozen.check_experiment(reg, frozen.load_experiment(repo, repo / "renamed.yaml"), repo)
    plan = ap.validate_plan(dict(cfgmod.load_yaml_strict(repo / ANALYSIS), ts_aggs=["mean"]))
    with pytest.raises(frozen.FrozenError, match="plan_sha256"):
        frozen.check_analysis_plan(reg, cfg, plan, repo)
    raw = cfgmod.load_yaml_strict(repo / STATS)
    raw["rq2"]["delta"] = 0.04
    with pytest.raises(frozen.FrozenError, match="stats_plan_sha256"):
        frozen.check_stats_plan(reg, sp.validate_stats_plan(raw), repo)


# ---------------------------------------------------------------- isolamento
def test_importing_frozen_does_not_load_torch():
    code = "import sys, src.utils.frozen; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


IDENTITY_MODULES = ["src/utils/config.py", "src/utils/schema.py", "src/utils/analysis_plan.py",
                    "src/pipeline/fit_plan.py", "src/stats/plan.py", "src/stats/inputs.py"]


@pytest.mark.parametrize("rel", IDENTITY_MODULES)
def test_registry_stays_outside_the_modules_that_compute_identities(rel):
    """``fit_key``, ``config_sha256``, ``plan_sha256``, ``analysis_id``, ``stats_plan_sha256`` e ``stats_id`` si
    calcolano in moduli che non conoscono il registro."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "utils.frozen" not in text and "import frozen" not in text and "registry.yaml" not in text


# ---------------------------------------------------------------- una sola radice (6a-bis)
LAYERS = {
    "base": (lambda root: frozen.base_path(root), lambda d: d["training"].__setitem__("patience", 11)),
    "models": (lambda root: frozen.models_dir(root) / "pca.yaml",
               lambda d: d["models"]["pca"].__setitem__("n_components", 0.95)),
}


@pytest.mark.parametrize("layer", sorted(LAYERS))
def test_inherited_layer_changed_after_freezing_is_refused(repo, layer):
    """``base.yaml`` o un file di ``configs/models`` di ``repo_root`` modificato senza aggiornare il registro:
    rifiuto in ``verify`` e nel controllo dello stadio, anche con la config caricata prima della modifica (nei run
    reali la modifica è anche committata; l'albero pulito si controlla in ``begin_run``, passo 6b)."""
    reg = frozen.verify(repo)
    cfg = frozen.load_experiment(repo, repo / EXP_CFG["official"])
    path, edit = LAYERS[layer]
    _edit_yaml(path(repo), edit)
    with pytest.raises(frozen.FrozenError, match="incoerente"):
        frozen.verify(repo)
    with pytest.raises(frozen.FrozenError, match="ricaricato da repo_root"):
        frozen.check_experiment(reg, cfg, repo)
    changed = frozen.load_experiment(repo, repo / EXP_CFG["official"])
    assert cfgmod.config_sha256(changed) != cfgmod.config_sha256(cfg)
    with pytest.raises(frozen.FrozenError, match="ricaricato da repo_root"):
        frozen.check_experiment(reg, changed, repo)


def test_layers_are_resolved_from_repo_root_not_from_the_code_root(repo):
    """Con ``base.yaml`` di ``repo_root`` diverso da quello del codice, la config caricata con i default del codice
    non passa il controllo dello stadio; quella caricata da ``repo_root`` sì."""
    _edit_yaml(frozen.base_path(repo), lambda d: d["training"].__setitem__("patience", 12))
    _write_yaml(repo / STATS, _stats_plan(_hashes(repo)))          # ricongelamento coerente con la nuova base
    _set_registry(repo, _registry(repo))
    reg = frozen.verify(repo)
    from_repo = frozen.load_experiment(repo, repo / EXP_CFG["official"])
    from_code = cfgmod.load_experiment(repo / EXP_CFG["official"])          # base.yaml del codice
    assert from_repo.training.patience == 12 and from_code.training.patience == 10
    frozen.check_experiment(reg, from_repo, repo)
    with pytest.raises(frozen.FrozenError, match="config_sha256"):
        frozen.check_experiment(reg, from_code, repo)
