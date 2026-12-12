"""
Aiutante dei test della catena di F11 (``scripts/f11_chain.ps1``; F10 passi 9a e 9c-bis).

``make_chain`` esegue la catena vera (``powershell.exe -File``) in un repository git in ``tmp_path`` con l'interprete
finto ``tests/fixtures/fake_cli.py``: codice d'uscita per passo (``codes``) e testo stampato per passo (``outputs``,
scritto in un file e ripetuto byte per byte dal finto). ``replay`` fa ripetere alla catena l'uscita reale di un
comando della CLI (test di conformità di 9c-bis: le espressioni della catena si provano con il motore .NET sulle
righe stampate davvero da ``fit`` e ``analyze``). Nessun dato, nessuna CLI vera.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.fixtures.git_repo import git, make_repo

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "f11_chain.ps1"
FAKE = ROOT / "tests" / "fixtures" / "fake_cli.py"
STEPS = ["fit_official", "analyze_official", "fit_official_tau0", "analyze_official_tau0"]
LOGS = "reports_local/f11"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")
LOG_ENCODING = "cp1252"          # uscita rediretta della CLI senza PYTHONIOENCODING (verifica di 9c)


def make_chain(tmp_path: Path, script: Path = SCRIPT) -> dict:
    repo = make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("reports_local/\nstore_official/\n", encoding="utf-8")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignora log e store")
    fake = tmp_path / "fake_python.cmd"
    fake.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="ascii")
    calls = tmp_path / "calls.jsonl"
    out_dir = tmp_path / "fake_outputs"

    def run(*args, codes=None, outputs=None, env_extra=None, cwd=None):
        out_files = {}
        for step, text in (outputs or {}).items():
            out_dir.mkdir(exist_ok=True)
            p = out_dir / f"{step}.txt"
            p.write_bytes(text.encode(LOG_ENCODING, "backslashreplace"))
            out_files[step] = str(p)
        env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
        env.update(FAKE_CALLS=str(calls), FAKE_CODES=json.dumps(codes or {}), FAKE_OUTPUT=json.dumps(out_files))
        env.update(env_extra or {})
        return subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                               str(script), "-Python", str(fake), *args], cwd=cwd or repo, env=env,
                              capture_output=True, text=True, timeout=300)
    return {"repo": repo, "run": run, "calls": calls}


def calls(chain) -> list:
    p = chain["calls"]
    return [json.loads(x)["step"] for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def events(chain) -> list:
    """Righe del file di stato senza data e ora."""
    lines = (chain["repo"] / LOGS / "chain_status.txt").read_text(encoding="utf-8").splitlines()
    return [line.split(" ", 1)[1] for line in lines]


def end_event(chain, step: str) -> str:
    """Ultima riga END del passo, senza la parte di data e ora."""
    return [e for e in events(chain) if e.startswith(f"END {step} ")][-1]


def check_conformity(tmp_path: Path, stage: str, output: str, k: int, run_id: str) -> None:
    """Conformità (9c-bis): la catena legge l'uscita reale ``output`` di ``stage`` (``fit`` o ``analyze``) con K = ``k``
    fit falliti nel run ``run_id``.
      * con codice 0: prosegue e annota ``run=<run_id> failed=<k>``;
      * con codice 1: prosegue se k ≥ 1 (annotazione uguale), altrimenti crash (codice 5);
      * prova di difetto: la stessa uscita con ``failed <k>`` scritto ``failed: <k>`` (formato cambiato) non è più un
        riepilogo: ``summary=missing`` e, con codice 1, crash."""
    step = f"{stage}_official_tau0"
    note = f"run={run_id} failed={k}"
    r = replay(tmp_path / "conf_0", stage, 0, output)
    assert r["returncode"] == 0 and r["end"] == f"END {step} exit=0 {note}", r
    r = replay(tmp_path / "conf_1", stage, 1, output)
    if k >= 1:
        assert r["returncode"] == 1 and r["end"] == f"END {step} exit=1 {note}", r
        assert r["calls"][-1] == "analyze_official_tau0" and r["events"][-1] == "DONE exit=1", r
    else:
        assert r["returncode"] == 5 and r["events"][-1] == f"STOP at {step} exit=1 crash", r
    altered = output.replace(f"failed {k}", f"failed: {k}")
    assert altered != output
    r = replay(tmp_path / "conf_defect", stage, 1, altered)
    assert r["end"] == f"END {step} exit=1 summary=missing" and r["returncode"] == 5, r


def replay(tmp_path: Path, stage: str, code: int, output: str) -> dict:
    """La catena ripete ``output`` (uscita reale di ``fit`` o ``analyze``) con codice ``code`` nel passo
    ``<stage>_official_tau0``, raggiunto con ``-From``. Restituisce codice della catena, eventi e passi chiamati."""
    step = f"{stage}_official_tau0"
    tmp_path.mkdir(parents=True, exist_ok=True)
    chain = make_chain(tmp_path)
    res = chain["run"]("-From", step, codes={step: code}, outputs={step: output})
    return {"returncode": res.returncode, "stderr": res.stderr, "events": events(chain), "calls": calls(chain),
            "end": end_event(chain, step), "step": step}
