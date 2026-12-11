"""
F10 passo 9a: script della catena di F11 (``scripts/f11_chain.ps1``; decisioni dell'utente del 2026-12-11).

Lo script gira davvero (``powershell.exe -File``) in un repository git in ``tmp_path``, con un interprete finto
(``-Python``: un ``.cmd`` che chiama ``tests/fixtures/fake_cli.py``) che registra ogni chiamata e restituisce il codice
d'uscita scelto per passo. Coperti: ordine dei passi, ripresa con ``-From`` (valore predefinito, valore sconosciuto),
prosecuzione con codice 1, arresto con 2, 3, 4, 130 e altri codici, rifiuto con albero sporco, con variabili
``*_NUM_THREADS``, con cartella dei log esistente senza ``-From``, fuori dalla radice del repository; elenco dei fit
falliti salvato prima della ripresa; log di una ripresa senza sovrascrivere. Nessun dato, nessuna CLI vera.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fixtures.git_repo import git, make_repo

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "f11_chain.ps1"
FAKE = ROOT / "tests" / "fixtures" / "fake_cli.py"
STEPS = ["fit_official", "analyze_official", "fit_official_tau0", "analyze_official_tau0"]
LOGS = "reports_local/f11"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="serve powershell.exe (Windows)")


@pytest.fixture
def chain(tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("reports_local/\nstore_official/\n", encoding="utf-8")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignora log e store")
    fake = tmp_path / "fake_python.cmd"
    fake.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="ascii")
    calls = tmp_path / "calls.jsonl"

    def run(*args, codes=None, env_extra=None, cwd=None):
        env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
        env.update(FAKE_CALLS=str(calls), FAKE_CODES=json.dumps(codes or {}))
        env.update(env_extra or {})
        res = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                              str(SCRIPT), "-Python", str(fake), *args], cwd=cwd or repo, env=env,
                             capture_output=True, text=True, timeout=300)
        return res
    return {"repo": repo, "run": run, "calls": calls}


def _calls(chain):
    p = chain["calls"]
    return [json.loads(x)["step"] for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def _status(chain):
    return (chain["repo"] / LOGS / "chain_status.txt").read_text(encoding="utf-8").splitlines()


def _events(chain):
    """Righe del file di stato senza data e ora."""
    return [line.split(" ", 1)[1] for line in _status(chain)]


# ---------------------------------------------------------------- ordine e prosecuzione
def test_all_steps_in_order_with_exit_0(chain):
    res = chain["run"]()
    assert res.returncode == 0, res.stderr
    assert _calls(chain) == STEPS
    ev = _events(chain)
    assert ev[0].startswith("CHAIN from=fit_official commit=")
    assert [e.split(" log=")[0] for e in ev[1:-1]] == [x for s in STEPS for x in (f"START {s}", f"END {s} exit=0")]
    assert ev[-1] == "DONE exit=0"
    for s in STEPS:                                                   # uscita della CLI nel log del passo
        assert f"fake {s}" in (chain["repo"] / LOGS / f"{s}.log").read_text(encoding="utf-8")
    assert not (chain["repo"] / LOGS / "failed_before_fit_official.csv").exists()   # solo con -From
    assert git(chain["repo"], "status", "--porcelain").strip() == ""  # log ignorati: albero pulito


def test_exact_cli_arguments(chain):
    chain["run"]()
    argv = [json.loads(x)["argv"] for x in chain["calls"].read_text(encoding="utf-8").splitlines()]
    assert argv == [
        ["-m", "src.cli", "fit", "configs/experiments/official/official.yaml"],
        ["-m", "src.cli", "analyze", "configs/experiments/official/official.yaml", "configs/analysis/official.yaml"],
        ["-m", "src.cli", "fit", "configs/experiments/official/official_tau0.yaml"],
        ["-m", "src.cli", "analyze", "configs/experiments/official/official_tau0.yaml",
         "configs/analysis/official.yaml"]]


def test_exit_1_continues_and_is_reported(chain):
    res = chain["run"](codes={"fit_official": 1, "fit_official_tau0": 1})
    assert res.returncode == 1
    assert _calls(chain) == STEPS
    assert "END fit_official exit=1" in [e.split(" log=")[0] for e in _events(chain)]
    assert _events(chain)[-1] == "DONE exit=1"


@pytest.mark.parametrize("code", [2, 3, 4, 130, 5, 255])
def test_other_codes_stop_the_chain(chain, code):
    res = chain["run"](codes={"analyze_official": code})
    assert res.returncode == code
    assert _calls(chain) == ["fit_official", "analyze_official"]
    assert _events(chain)[-1] == f"STOP at analyze_official exit={code}"


# ---------------------------------------------------------------- ripresa
def test_from_resumes_at_the_given_step(chain):
    res = chain["run"]("-From", "fit_official_tau0")
    assert res.returncode == 0, res.stderr
    assert _calls(chain) == STEPS[2:]
    assert _events(chain)[0].startswith("CHAIN from=fit_official_tau0")


def test_default_from_is_the_first_step_and_unknown_from_is_refused(chain):
    res = chain["run"]("-From", "fit_tau0")
    assert res.returncode == 2 and "sconosciuto" in res.stderr
    assert _calls(chain) == [] and not (chain["repo"] / LOGS).exists()
    res = chain["run"]("-From", "")
    assert res.returncode == 2 and _calls(chain) == []


def test_resume_saves_failed_fits_and_does_not_overwrite_logs(chain):
    repo = chain["repo"]
    assert chain["run"](codes={"analyze_official": 130}).returncode == 130
    fits = repo / "store_official" / "fits"
    metas = {
        "k_failed": {"status": "failed", "machine": "machine-1-2", "model": {"name": "lstm_autoencoder"},
                     "seed": {"key_seed": 43}, "created_by": {"experiment": "official", "run_id": "r1"},
                     "error": {"type": "RuntimeError", "phase": "fit", "message": "boom, con virgola\nriga 2"}},
        "k_ok": {"status": "complete", "machine": "machine-1-2", "model": {"name": "pca"}, "seed": {"key_seed": 0},
                 "created_by": {"experiment": "official", "run_id": "r1"}},
    }
    for key, meta in metas.items():
        (fits / key).mkdir(parents=True)
        (fits / key / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    old_log = (repo / LOGS / "analyze_official.log").read_text(encoding="utf-8")
    res = chain["run"]("-From", "analyze_official")
    assert res.returncode == 0, res.stderr
    with open(repo / LOGS / "failed_before_analyze_official.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows == [{"fit_key": "k_failed", "experiment": "official", "run_id": "r1", "machine": "machine-1-2",
                     "model": "lstm_autoencoder", "seed": "43", "phase": "fit", "error_type": "RuntimeError",
                     "error": "boom, con virgola"}]
    assert (repo / LOGS / "analyze_official.log").read_text(encoding="utf-8") == old_log
    assert (repo / LOGS / "analyze_official.2.log").is_file()
    ev = _events(chain)
    assert any(e.startswith("FAILED_BEFORE analyze_official n=1") for e in ev)
    assert _calls(chain) == ["fit_official", "analyze_official", "analyze_official", "fit_official_tau0",
                             "analyze_official_tau0"]


def test_resume_without_store_writes_an_empty_list(chain):
    assert chain["run"]("-From", "analyze_official").returncode == 0
    lines = (chain["repo"] / LOGS / "failed_before_analyze_official.csv").read_text(encoding="utf-8-sig")
    assert lines.splitlines() == ["fit_key,experiment,run_id,machine,model,seed,phase,error_type,error"]


# ---------------------------------------------------------------- rifiuti prima di partire
def _refused(chain, res, match):
    assert res.returncode == 2 and match in res.stderr, (res.returncode, res.stderr)
    assert _calls(chain) == []


def test_dirty_tree_is_refused(chain):
    (chain["repo"] / "tracked.txt").write_text("v2\n", encoding="utf-8")
    _refused(chain, chain["run"](), "albero git modificato")
    assert not (chain["repo"] / LOGS).exists()
    git(chain["repo"], "checkout", "--", "tracked.txt")
    (chain["repo"] / "nuovo.txt").write_text("x\n", encoding="utf-8")       # file non tracciato
    _refused(chain, chain["run"](), "albero git modificato")


@pytest.mark.parametrize("var", ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XYZ_NUM_THREADS"])
def test_num_threads_variables_are_refused(chain, var):
    _refused(chain, chain["run"](env_extra={var: "1"}), var)


def test_existing_log_dir_without_from_is_refused(chain):
    (chain["repo"] / LOGS).mkdir(parents=True)
    _refused(chain, chain["run"](), "esiste: per riprendere")
    assert chain["run"]("-From", "fit_official").returncode == 0           # con -From la ripresa è ammessa
    assert _calls(chain) == STEPS


def test_outside_the_repository_root_is_refused(chain):
    sub = chain["repo"] / "sub"
    sub.mkdir()
    _refused(chain, chain["run"](cwd=sub), "radice del repository")


def test_defaults_are_the_f11_ones():
    text = SCRIPT.read_text(encoding="utf-8-sig")
    assert '[string]$From = "fit_official"' in text
    assert '[string]$Python = "C:\\Users\\predi\\venvs\\smd_m1\\Scripts\\python.exe"' in text
    assert '[string]$LogDir = "reports_local\\f11"' in text and '[string]$StoreRoot = "store_official"' in text
    assert SCRIPT.read_bytes().startswith(b"\xef\xbb\xbf")                 # UTF-8 con BOM per PowerShell 5.1
