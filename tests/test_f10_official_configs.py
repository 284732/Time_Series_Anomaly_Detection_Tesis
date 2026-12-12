"""
F10 passo 7: config ufficiali generate da ``configs/tuning/selected.yaml`` (``src/tuning/official.py``,
``scripts/make_official_experiments.py``; note del 2026-12-02 e del 2026-12-04 su D-09, D-42, D-69, D-73 P6 (ii)).

Criterio (utente, 2026-12-04): nessun valore scritto a mano; ogni valore viene da un file sorgente verificato
(``selected.yaml``, ``base.yaml``, ``dev_machines.yaml``) o da una costante del generatore con il suo ID di decisione,
controllata qui. Sola lettura di config: nessun dato, nessuno store, registro reale non modificato (dal passo 9c le sue voci
name, config e config_sha256 devono coincidere con i file generati). Ogni controllo
sui file veri ha la sua prova di difetto (stesso controllo su una copia alterata, che deve fallire).
"""

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.data import manifest as mf
from src.pipeline.fit_plan import plan_tasks
from src.tuning import grid as tg
from src.tuning import official as off
from src.tuning import split_variant as sv
from src.utils import config as cfgmod
from src.utils import frozen
from src.utils import schema
from src.utils.config import load_yaml_strict
from src.utils.schema import ConfigError

ROOT = Path(__file__).resolve().parents[1]
ODIR = ROOT / "configs" / "experiments" / "official"
F9_CANONICAL = ROOT / "configs" / "experiments" / "tuning" / "split_60_20_20.yaml"
FILE_P, FILE_T = list(off.EXPERIMENTS)          # official.yaml, official_tau0.yaml
SEEDS = [42, 43, 44, 45, 46]                    # D-09, nota del 2026-12-02
RUN_MODELS = ["pca", "pca_pointwise", "conv_autoencoder", "conv_autoencoder_untrained", "lstm_autoencoder",
              "lstm_autoencoder_untrained", "lstm_forecaster", "rolling_zscore", "input_norm"]


@pytest.fixture(scope="module")
def selected():
    return sv.load_selected()


@pytest.fixture(scope="module")
def cfgs():
    """Config risolte con base.yaml e configs/models della radice (come gli stadi official, 6a-bis)."""
    return {f: frozen.load_experiment(ROOT, ODIR / f) for f in off.EXPERIMENTS}


def _raw(name):
    return yaml.safe_load((ODIR / name).read_text(encoding="utf-8"))


def _leaves(d, prefix=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_leaves(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: d}


def _payloads(cfg):
    """(macchina, modello, seed) → fit_payload, con data_version fittizia uguale per tutti gli esperimenti."""
    return {(m, name, s): cfgmod.fit_payload(cfg, m, name, s, f"dv-{m}")
            for m in cfg.data.machines for name in cfg.run_models for s in cfg.seeds}


# ------------------------------------------------------------------ controlli (usati sui file veri e sulle copie)
def check_models_match_selected(cfg, selected):
    """params e config_id della config risolta = selected.yaml (AE non addestrati compresi), ordine di V1."""
    assert list(cfg.run_models) == RUN_MODELS
    want = selected.models()
    assert list(want) == RUN_MODELS
    for m in RUN_MODELS:
        got = cfg.models[m]
        assert cfgmod.canonical_json(dict(got.params)) == cfgmod.canonical_json(want[m]), m
        assert cfgmod.config_id(got) == cfgmod.config_id(schema.ModelSpec(m, dict(
            schema._validate_model(m, copy.deepcopy(want[m]), m).params))), m
    for name, d in selected.derived.items():
        p = dict(cfg.models[name].params)
        assert p.pop(schema.SCORE_BATCH_KEY) == cfg.training.batch_size
        assert cfgmod.canonical_json(p) == cfgmod.canonical_json(dict(cfg.models[d["from"]].params))


def check_seeds(cfg):
    assert list(cfg.seeds) == SEEDS


def check_eval_machines(cfg):
    spec = mf.load_dataset_spec(mf.spec_path_for(cfg.data.dataset, ROOT / "configs" / "datasets"))
    roles = mf.load_role_split(spec.split_file)
    machines = list(cfg.data.machines)
    assert isinstance(cfg.data.machines, tuple)                       # nomi espliciti, non il simbolo "eval"
    assert machines == list(roles["eval"]) and len(machines) == 22    # D-08, ordine del file
    assert not set(machines) & set(roles["dev"])
    assert set(machines) <= set(spec.machines)


def check_pair_differs_only_in_tau(cp, ct):
    a, b = _leaves(cp), _leaves(ct)
    assert set(a) == set(b)
    assert sorted(k for k in a if a[k] != b[k]) == ["experiment.name", "preprocessing.min_range"]
    assert a["preprocessing.min_range"] == 0.02 and b["preprocessing.min_range"] == 0.0


def check_fit_payloads_differ_only_in_preprocessing(cfg_p, cfg_t):
    pa, pb = _payloads(cfg_p), _payloads(cfg_t)
    assert set(pa) == set(pb) and len(pa) == 22 * 9 * 5
    for k in pa:
        a, b = dict(pa[k]), dict(pb[k])
        assert a.pop("preprocessing") != b.pop("preprocessing"), k
        assert a == b, k
    for m in cfg_p.run_models:
        assert cfgmod.config_id(cfg_p.models[m]) == cfgmod.config_id(cfg_t.models[m])
    kp = {t.fit_key for t in plan_tasks(cfg_p, cfg_p.data.machines, {x: f"dv-{x}" for x in cfg_p.data.machines})}
    kt = {t.fit_key for t in plan_tasks(cfg_t, cfg_t.data.machines, {x: f"dv-{x}" for x in cfg_t.data.machines})}
    assert kp and not kp & kt


# ------------------------------------------------------------------ file
def test_folder_has_exactly_the_two_generated_files():
    assert sorted(p.name for p in ODIR.iterdir()) == sorted(off.EXPERIMENTS)
    files = off.generate()
    assert set(files) == set(off.EXPERIMENTS)
    for name, text in files.items():
        assert (ODIR / name).read_text(encoding="utf-8") == text, name


def test_header_declares_sources_constants_and_scoring(selected):
    for name in off.EXPERIMENTS:
        text = (ODIR / name).read_text(encoding="utf-8")
        assert text.startswith("# GENERATO da scripts/make_official_experiments.py")
        assert selected.sha256 in text
        for m in RUN_MODELS:
            assert f"#   {m}: " in text and "scoring " + "/".join(selected.scoring(m)) in text, m
        for ref in ("D-09", "D-42", "D-08", "D-69"):
            assert ref in text


# ------------------------------------------------------------------ contenuto
def test_kind_names_store_and_seeds(cfgs):
    assert [cfgs[f].name for f in (FILE_P, FILE_T)] == ["official", "official_tau0"]
    for c in cfgs.values():
        assert c.kind == "official" and c.store_root == "store_official"
        check_seeds(c)


def test_store_official_is_gitignored():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "store_official/" in lines
    r = subprocess.run(["git", "check-ignore", "-q", "store_official/x"], cwd=ROOT)
    assert r.returncode == 0


def test_models_params_and_config_id_match_selected(cfgs, selected):
    for c in cfgs.values():
        check_models_match_selected(c, selected)


def test_same_models_and_protocol_as_the_f9_canonical_experiment(cfgs):
    f9 = cfgmod.load_experiment(F9_CANONICAL)
    c = cfgs[FILE_P]
    assert c.run_models == f9.run_models
    for m in c.run_models:
        assert cfgmod.config_id(c.models[m]) == cfgmod.config_id(f9.models[m]), m
    for field in ("split", "preprocessing", "windows", "training", "device"):
        assert getattr(c, field) == getattr(f9, field), field
    assert (c.data.dataset, c.data.data_dir) == (f9.data.dataset, f9.data.data_dir)


def test_protocol_of_official_is_base_and_tau_is_canonical(cfgs):
    base = load_yaml_strict(tg.DEFAULT_BASE)
    raw = _raw(FILE_P)
    for block in ("device", "split", "preprocessing", "windows", "training"):
        assert raw[block] == base[block], block
    assert cfgs[FILE_P].preprocessing.min_range == 0.02 == off.CANONICAL_MIN_RANGE      # D-40
    assert cfgs[FILE_T].preprocessing.min_range == 0.0 == off.TAU0_MIN_RANGE           # D-42


def test_only_eval_machines(cfgs):
    for c in cfgs.values():
        check_eval_machines(c)


def test_pair_differs_only_in_name_and_min_range():
    check_pair_differs_only_in_tau(_raw(FILE_P), _raw(FILE_T))


def test_fit_payloads_identical_except_preprocessing(cfgs):
    check_fit_payloads_differ_only_in_preprocessing(cfgs[FILE_P], cfgs[FILE_T])


# ------------------------------------------------------------------ protezioni del passo 6
def test_configs_pass_the_pure_official_checks(cfgs, monkeypatch):
    monkeypatch.chdir(ROOT)                                            # P-b
    for c in cfgs.values():
        frozen.check_official_config(c, ROOT)
        spec = mf.load_dataset_spec(mf.spec_path_for(c.data.dataset, ROOT / "configs" / "datasets"))
        roles = mf.load_role_split(spec.split_file)
        role_of = lambda m: next(r for r in ("dev", "eval") if m in roles[r])  # noqa: E731
        assert frozen.non_eval_refusal("fit", c.data.machines, role_of) is None


def test_configs_pass_verify_files_with_an_in_memory_registry(cfgs):
    exps = tuple(frozen.FrozenExperiment(c.name, f"configs/experiments/official/{f}", cfgmod.config_sha256(c), None,
                                         None) for f, c in cfgs.items())
    frozen.verify_files(ROOT, frozen.FrozenRegistry(complete=False, experiments=exps, stats_plan=None))


def check_registered_configs(root, cfgs):
    """(9c) Voci del registro reale: name, config e config_sha256 uguali a quelli dei file generati. Lo stato completo
    del registro (code, piani, complete) lo fissa solo ``check_registry_at_9c`` in ``test_f10_official_plans.py``."""
    real = frozen.load_registry(root)
    got = [(e.name, e.config, e.config_sha256) for e in real.experiments]
    want = [(c.name, f"configs/experiments/official/{f}", cfgmod.config_sha256(c)) for f, c in cfgs.items()]
    assert got == want


def test_registered_configs_equal_generated_files(cfgs):
    check_registered_configs(ROOT, cfgs)


@pytest.mark.parametrize("field", ["name", "config", "config_sha256", "missing"])
def test_defect_registered_configs_differ(cfgs, tmp_path, field):
    root = tmp_path / "root"
    (root / "configs" / "frozen").mkdir(parents=True)
    raw = load_yaml_strict(frozen.registry_path(ROOT))
    if field == "missing":
        raw["experiments"] = raw["experiments"][:1]
    else:
        raw["experiments"][1][field] = {"name": "official_tau1", "config": "configs/experiments/official/x.yaml",
                                        "config_sha256": "0" * 64}[field]
    frozen.registry_path(root).write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    frozen.load_registry(root)                                         # registro valido: lo scarta solo il controllo
    with pytest.raises(AssertionError):
        check_registered_configs(root, cfgs)


# ------------------------------------------------------------------ prove di difetto dei controlli
def _cfg_from(raw):
    """Config risolta da una copia (alterata) del file, con gli stessi livelli di load_experiment."""
    return schema.validate_experiment(cfgmod.merge_layers(load_yaml_strict(tg.DEFAULT_BASE),
                                                          cfgmod.load_models_layer(ROOT / "configs" / "models"), raw))


def test_defect_params_differ_from_selected(selected):
    raw = _raw(FILE_P)
    raw["models"]["lstm_forecaster"]["hidden_dim"] = 64
    with pytest.raises(AssertionError):
        check_models_match_selected(_cfg_from(raw), selected)


def test_defect_untrained_architecture_differs(selected):
    raw = _raw(FILE_P)
    raw["models"]["lstm_autoencoder_untrained"]["latent_dim"] = 8      # validatore di D-69 lo rifiuta già
    with pytest.raises(ConfigError, match="D-69"):
        _cfg_from(raw)


def test_defect_seed_missing():
    raw = _raw(FILE_P)
    raw["experiment"]["seeds"] = SEEDS[:4]
    with pytest.raises(AssertionError):
        check_seeds(_cfg_from(raw))


def test_defect_dev_machine_in_list():
    raw = _raw(FILE_P)
    raw["data"]["machines"] = raw["data"]["machines"][:-1] + ["machine-1-1"]
    with pytest.raises(AssertionError):
        check_eval_machines(_cfg_from(raw))


def test_defect_symbolic_eval_machines():
    raw = _raw(FILE_P)
    raw["data"]["machines"] = "eval"
    with pytest.raises(AssertionError):
        check_eval_machines(_cfg_from(raw))


@pytest.mark.parametrize("mutate", [
    lambda r: r["training"].update(patience=5),
    lambda r: r["preprocessing"].update(min_range=0.01),
    lambda r: r["experiment"].update(seeds=SEEDS[::-1]),
])
def test_defect_pair_differs_elsewhere(mutate):
    rt = _raw(FILE_T)
    mutate(rt)
    with pytest.raises(AssertionError):
        check_pair_differs_only_in_tau(_raw(FILE_P), rt)


def test_defect_fit_payload_differs_outside_preprocessing(cfgs):
    rt = _raw(FILE_T)
    rt["windows"]["train_step"] = 10
    with pytest.raises(AssertionError):
        check_fit_payloads_differ_only_in_preprocessing(cfgs[FILE_P], _cfg_from(rt))


def test_defect_ae_without_untrained_is_refused(monkeypatch):
    monkeypatch.chdir(ROOT)
    raw = _raw(FILE_P)
    raw["run_models"].remove("conv_autoencoder_untrained")
    with pytest.raises(frozen.OfficialRefused, match="D-69"):
        frozen.check_official_config(_cfg_from(raw), ROOT)


# ------------------------------------------------------------------ prove di difetto del generatore
def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


def test_defect_altered_selected_is_rejected(tmp_path):
    raw = load_yaml_strict(sv.DEFAULT_SELECTED)
    raw["selected"]["pca"]["params"]["n_components"] = 0.98
    with pytest.raises(ConfigError, match="diversi dal punto"):
        off.generate(selected_path=_write(tmp_path, "selected.yaml", raw))


def test_defect_base_min_range_not_canonical(tmp_path):
    base = load_yaml_strict(tg.DEFAULT_BASE)
    base["preprocessing"]["min_range"] = 0.01
    with pytest.raises(ConfigError, match="D-40"):
        off.generate(base_path=_write(tmp_path, "base.yaml", base))


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d["eval"].pop(), "22"),
    (lambda d: d["eval"].append("machine-1-1"), "dev"),
    (lambda d: d["eval"].append(d["eval"][0]), "ripetute"),
])
def test_defect_machine_split_is_rejected(tmp_path, mutate, match):
    d = load_yaml_strict(tg.DEFAULT_DEV)
    mutate(d)
    with pytest.raises(ConfigError, match=match):
        off.generate(dev_path=_write(tmp_path, "dev_machines.yaml", d))


# ------------------------------------------------------------------ script
def _script(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "make_official_experiments.py"),
                           *map(str, args)], capture_output=True, encoding="utf-8", env=env)


def test_script_check_mode(tmp_path):
    assert _script("--check").returncode == 0
    r = _script("--check", "--out", tmp_path)
    assert r.returncode == 1 and "diverso o mancante" in r.stdout
    assert _script("--out", tmp_path).returncode == 0
    assert _script("--check", "--out", tmp_path).returncode == 0
    (tmp_path / FILE_T).write_text((tmp_path / FILE_T).read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _script("--check", "--out", tmp_path).returncode == 1
    raw = load_yaml_strict(sv.DEFAULT_SELECTED)
    raw["selected"].pop("pca")
    assert _script("--check", "--selected", _write(tmp_path, "bad.yaml", raw)).returncode == 2


def test_script_refuses_extra_yaml_in_the_folder(tmp_path):
    assert _script("--out", tmp_path).returncode == 0
    (tmp_path / "official_extra.yaml").write_text("x: 1\n", encoding="utf-8")
    before = {p.name: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()}
    (tmp_path / FILE_P).unlink()
    r = _script("--out", tmp_path)
    assert r.returncode == 1 and "official_extra.yaml" in r.stderr
    assert not (tmp_path / FILE_P).exists()                            # nessuna scrittura
    assert {p.name for p in tmp_path.iterdir()} == set(before) - {FILE_P}


def test_other_generators_unaffected():
    for s in ("make_tuning_experiments.py", "make_split_experiments.py"):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / s), "--check"], capture_output=True,
                           encoding="utf-8", env=env)
        assert r.returncode == 0, (s, r.stdout, r.stderr)
