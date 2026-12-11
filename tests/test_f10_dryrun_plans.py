"""F10 passo 8f: file della prova generale su macchine dev (``scripts/make_dryrun_plans.py``).

File uguali all'uscita del generatore; macchine dev; differenze dalle config e dal piano statistico ufficiali solo nei
campi dichiarati; piano di analisi ufficiale usato così com'è (``n_past`` veri); store separato e escluso da git.
Prove di difetto: macchina non dev, campo non dichiarato cambiato in una config o nel piano statistico."""

import copy
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.stats import plan as sp
from src.tuning import official_plans as op
from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils import frozen
from src.utils.schema import ConfigError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_dryrun_plans.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("make_dryrun_plans", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


md = _load_script()


@pytest.fixture(scope="module")
def built():
    return md.build(ROOT)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_differences(official: dict, dryrun: dict) -> set:
    a, b = flatten(official), flatten(dryrun)
    return {k for k in set(a) | set(b) if a.get(k, "<assente>") != b.get(k, "<assente>")}


def stats_differences(official: dict, dryrun: dict) -> set:
    """Campi di primo livello diversi, dopo aver riportato i nomi degli esperimenti a quelli ufficiali."""
    back = md.rename_experiments(dryrun, {v: k for k, v in md.NAMES.items()})
    return {k for k in set(official) | set(back) if official.get(k) != back.get(k)}


# ---------------------------------------------------------------- file e generatore
def test_files_equal_generator_output():
    files = md.generate(ROOT)
    assert sorted(files) == sorted([f"{md.EXPERIMENTS_REL}/{n}.yaml" for n in md.NAMES.values()] + [md.STATS_REL])
    for rel, text in files.items():
        assert (ROOT / rel).read_text(encoding="utf-8") == text, rel
    assert sorted(p.name for p in (ROOT / md.EXPERIMENTS_REL).iterdir()) == sorted(f"{n}.yaml" for n in md.NAMES.values())


def test_check_mode_passes():
    r = subprocess.run([sys.executable, str(SCRIPT), "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- macchine, seed, store
def test_machines_are_dev():
    split = cfgmod.load_yaml_strict(ROOT / op.DEV_REL)
    assert md.MACHINES == ["machine-1-7", "machine-2-6"]
    assert set(md.MACHINES) <= set(split["dev"]) and not set(md.MACHINES) & set(split["eval"])


def test_resolved_configs(built):
    for name in md.NAMES.values():
        cfg = frozen.load_experiment(ROOT, ROOT / md.EXPERIMENTS_REL / f"{name}.yaml")
        assert (cfg.name, cfg.kind, list(cfg.seeds), list(cfg.data.machines)) == \
               (name, "exploratory", [42, 43], md.MACHINES)
        assert Path(cfg.store_root).name == "store_dryrun"


def test_store_is_separate_and_ignored():
    assert md.STORE_ROOT not in ("store", "store_official")
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "store_dryrun/" in lines


# ---------------------------------------------------------------- differenze dichiarate
@pytest.mark.parametrize("official_name", sorted(md.NAMES))
def test_config_differs_only_in_declared_fields(official_name):
    off = cfgmod.load_yaml_strict(ROOT / op.EXPERIMENTS_REL / op.EXPERIMENTS[official_name])
    dry = cfgmod.load_yaml_strict(ROOT / md.EXPERIMENTS_REL / f"{md.NAMES[official_name]}.yaml")
    assert config_differences(off, dry) == set(md.CONFIG_DIFFERENCES)


def test_models_and_config_ids_unchanged():
    for official_name, name in md.NAMES.items():
        off = frozen.load_experiment(ROOT, ROOT / op.EXPERIMENTS_REL / op.EXPERIMENTS[official_name])
        dry = frozen.load_experiment(ROOT, ROOT / md.EXPERIMENTS_REL / f"{name}.yaml")
        assert dry.run_models == off.run_models
        assert {m: cfgmod.config_id(dry.models[m]) for m in dry.run_models} == \
               {m: cfgmod.config_id(off.models[m]) for m in off.run_models}


def test_stats_plan_differs_only_in_declared_fields(built):
    official = cfgmod.load_yaml_strict(ROOT / op.STATS_REL)
    dry = cfgmod.load_yaml_strict(ROOT / md.STATS_REL)
    assert stats_differences(official, dry) == set(md.STATS_DIFFERENCES)
    assert dry["stats"] == {"name": "f10_dryrun_stats", "kind": "exploratory", "machine_role": "dev"}
    assert dry["rq2"] is None and dry["rq3"] is None and dry["primary_experiment"] == "f10_dryrun"
    sp.validate_stats_plan(copy.deepcopy(dry))


def test_inputs_point_to_dryrun_configs_and_official_analysis_plan():
    dry = cfgmod.load_yaml_strict(ROOT / md.STATS_REL)
    psha = ap.plan_sha256(ap.load_analysis_plan(ROOT / op.ANALYSIS_REL))
    assert [i["experiment"] for i in dry["inputs"]] == list(md.NAMES.values())
    for inp in dry["inputs"]:
        cfg = frozen.load_experiment(ROOT, ROOT / md.EXPERIMENTS_REL / f"{inp['experiment']}.yaml")
        assert inp["config_sha256"] == cfgmod.config_sha256(cfg) and inp["plan_sha256"] == psha


def test_analysis_plan_is_official_with_real_n_past():
    plan = ap.load_analysis_plan(ROOT / md.ANALYSIS_REL)
    assert md.ANALYSIS_REL == "configs/analysis/official.yaml"
    assert sorted({n for _, n in plan.roll_quantile + plan.roll_robust_z}) == [720, 1440] == list(op.N_PAST)
    for name in md.NAMES.values():
        ap.check_plan_for_experiment(plan, frozen.load_experiment(ROOT, ROOT / md.EXPERIMENTS_REL / f"{name}.yaml"))


# ---------------------------------------------------------------- prove di difetto
def _copy_configs(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    return tmp_path


def test_defect_non_dev_machine_is_refused(tmp_path, monkeypatch):
    root = _copy_configs(tmp_path)
    monkeypatch.setattr(md, "MACHINES", ["machine-1-7", "machine-1-2"])          # machine-1-2 è eval
    with pytest.raises(ConfigError, match="non dev"):
        md.build(root)


def test_defect_undeclared_config_change_is_detected():
    off = cfgmod.load_yaml_strict(ROOT / op.EXPERIMENTS_REL / "official.yaml")
    dry = cfgmod.load_yaml_strict(ROOT / md.EXPERIMENTS_REL / "f10_dryrun.yaml")
    dry["training"]["max_epochs"] = 2
    assert config_differences(off, dry) == set(md.CONFIG_DIFFERENCES) | {"training.max_epochs"}


@pytest.mark.parametrize("path", [("rq2_absent", None), ("rq1a", "eta2_principal"), ("exclusions", "nonfinite_loss")])
def test_defect_undeclared_stats_change_is_detected(path):
    official = cfgmod.load_yaml_strict(ROOT / op.STATS_REL)
    dry = cfgmod.load_yaml_strict(ROOT / md.STATS_REL)
    top, key = path
    if top == "rq2_absent":                     # rq2 di prova con il contenuto ufficiale: rq2 non risulta diverso
        dry["rq2"] = copy.deepcopy(official["rq2"])
        assert stats_differences(official, dry) == set(md.STATS_DIFFERENCES) - {"rq2"}
        return
    dry[top][key] = "changed"
    assert stats_differences(official, dry) == set(md.STATS_DIFFERENCES) | {top}


def test_defect_stale_file_fails_check(tmp_path):
    root = _copy_configs(tmp_path)
    p = root / md.STATS_REL
    p.write_text(p.read_text(encoding="utf-8").replace("name: f10_dryrun_stats", "name: f10_dryrun_altro"), encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPT), "--check", "--root", str(root)], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 1 and "diverso o mancante" in r.stdout
