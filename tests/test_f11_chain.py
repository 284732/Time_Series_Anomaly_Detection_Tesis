"""
F10 passo 9a: script della catena di F11 (``scripts/f11_chain.ps1``; decisioni dell'utente del 2026-12-11).

Lo script gira davvero (``powershell.exe -File``) in un repository git in ``tmp_path``, con un interprete finto
(``-Python``: un ``.cmd`` che chiama ``tests/fixtures/fake_cli.py``) che registra ogni chiamata e restituisce il codice
d'uscita scelto per passo. Coperti: ordine dei passi, ripresa con ``-From`` (valore predefinito, valore sconosciuto),
prosecuzione con codice 1, arresto con 2, 3, 4, 130 e altri codici, rifiuto con albero sporco, con variabili
``*_NUM_THREADS``, con cartella dei log esistente senza ``-From``, fuori dalla radice del repository; elenco dei fit
falliti salvato prima della ripresa; log di una ripresa senza sovrascrivere. Nessun dato, nessuna CLI vera.

9c-bis (utente, 2026-12-12): il codice 1 prosegue solo con esattamente una riga di riepilogo valida della CLI nel log
del passo e almeno un fit fallito; altrimenti è un crash (riga «crash», codice 5). La riga END annota sempre
``run=<id> failed=<K>`` oppure ``summary=missing``. Ogni caso ha la sua prova di difetto (copia della catena con il
controllo indebolito). La conformità con le righe stampate davvero dalla CLI è nei test di F5 e F6
(``tests/fixtures/chain_replay.py``).
"""

import csv
import json

import pytest

from tests.fixtures.chain_replay import LOGS, POWERSHELL, SCRIPT, STEPS, end_event, make_chain
from tests.fixtures.chain_replay import calls as _calls
from tests.fixtures.chain_replay import events as _events
from tests.fixtures.git_repo import git

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="serve powershell.exe (Windows)")

RUN_ID = "20261214T190000-0123abcd"
FIT_LINE = f"run {RUN_ID}: fitted 12, skipped 3, failed {{k}}"
ANALYZE_LINE = (f"analisi 0123456789ab pubblicata in C:\\repo\\store_official\\runs\\official\\official\\analyses\\"
                f"0123456789ab (run {RUN_ID}): righe free 10, thr 20, fits 30 (failed {{k}}); righe NaN 0; righe legacy 0")


def _out(line, k):
    """Uscita finta di un passo: righe di contorno, riepilogo con K = k, una riga successiva."""
    return f"[INFO] Loading ...\n{line.format(k=k)}\n  failed: machine-1-1 pca seed=- abc fase fit: X\n"


@pytest.fixture
def chain(tmp_path):
    return make_chain(tmp_path)


# ---------------------------------------------------------------- ordine e prosecuzione
def test_all_steps_in_order_with_exit_0(chain):
    res = chain["run"]()
    assert res.returncode == 0, res.stderr
    assert _calls(chain) == STEPS
    ev = _events(chain)
    assert ev[0].startswith("CHAIN from=fit_official commit=")
    assert [e.split(" log=")[0] for e in ev[1:-1]] == [x for s in STEPS
                                                       for x in (f"START {s}", f"END {s} exit=0 summary=missing")]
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


# ---------------------------------------------------------------- 9c-bis: codice 1 = fit falliti solo con riepilogo
def test_exit_1_with_a_valid_summary_continues_and_is_reported(chain):                     # caso 1
    res = chain["run"](codes={"fit_official": 1, "analyze_official": 1},
                       outputs={"fit_official": _out(FIT_LINE, 2), "analyze_official": _out(ANALYZE_LINE, 2)})
    assert res.returncode == 1, res.stderr
    assert _calls(chain) == STEPS
    assert end_event(chain, "fit_official") == f"END fit_official exit=1 run={RUN_ID} failed=2"
    assert end_event(chain, "analyze_official") == f"END analyze_official exit=1 run={RUN_ID} failed=2"
    assert _events(chain)[-1] == "DONE exit=1"


def _crash(chain, res, step):
    assert res.returncode == 5, (res.returncode, res.stderr)
    assert _calls(chain) == STEPS[:STEPS.index(step) + 1]
    assert _events(chain)[-1] == f"STOP at {step} exit=1 crash"


def test_exit_1_without_summary_is_a_crash(chain):                                         # caso 2
    tb = "Traceback (most recent call last):\n  File \"x\", line 1\nRuntimeError: errore imprevisto →\n"
    res = chain["run"](codes={"analyze_official": 1}, outputs={"analyze_official": tb})
    _crash(chain, res, "analyze_official")
    assert end_event(chain, "analyze_official") == "END analyze_official exit=1 summary=missing"


@pytest.mark.parametrize("step, line", [("fit_official", FIT_LINE), ("analyze_official", ANALYZE_LINE)])
def test_exit_1_with_summary_but_no_failed_fit_is_a_crash(chain, step, line):              # caso 3
    res = chain["run"](codes={step: 1}, outputs={step: _out(line, 0)})
    _crash(chain, res, step)
    assert end_event(chain, step) == f"END {step} exit=1 run={RUN_ID} failed=0"


MALFORMED = {
    "truncated": _out(FIT_LINE, 2).replace(", failed 2", ", fail"),
    "two_summaries": _out(FIT_LINE, 2) + FIT_LINE.format(k=1) + "\n",
    "missing_field": _out(FIT_LINE, 2).replace(", skipped 3", ""),
    "leading_text": _out(FIT_LINE, 2).replace(f"run {RUN_ID}", f"xx run {RUN_ID}"),
    "trailing_text": _out(FIT_LINE, 2).replace(", failed 2\n", ", failed 2 altro\n"),
    "uppercase": _out(FIT_LINE, 2).replace("fitted", "FITTED"),
    "other_stage": _out(ANALYZE_LINE, 2),             # riepilogo di analyze nel log di un fit
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_exit_1_with_malformed_summary_is_a_crash(chain, case):                            # caso 4
    res = chain["run"](codes={"fit_official": 1}, outputs={"fit_official": MALFORMED[case]})
    _crash(chain, res, "fit_official")
    assert end_event(chain, "fit_official") == "END fit_official exit=1 summary=missing"


def test_exit_0_is_annotated_and_continues(chain):                                         # caso 5 (codice 0)
    res = chain["run"](outputs={"fit_official": _out(FIT_LINE, 0)})
    assert res.returncode == 0, res.stderr
    assert _calls(chain) == STEPS
    assert end_event(chain, "fit_official") == f"END fit_official exit=0 run={RUN_ID} failed=0"
    assert end_event(chain, "analyze_official") == "END analyze_official exit=0 summary=missing"
    assert _events(chain)[-1] == "DONE exit=0"


# ---------------------------------------------------------------- prove di difetto (catena indebolita in tmp_path)
WEAKENED = {
    # il codice 1 prosegue sempre, come prima di 9c-bis
    "no_check": ("if ($sum -and $sum.Failed -ge 1) {", "if ($true) {"),
    # più righe di riepilogo accettate (si prende la prima)
    "accept_many": ("if ($found.Count -ne 1) { return $null }", "if ($found.Count -lt 1) { return $null }"),
    # K = 0 accettato
    "accept_zero": ("if ($sum -and $sum.Failed -ge 1) {", "if ($sum) {"),
    # nessuna annotazione nella riga END
    "no_note": ('END $step exit=$rc $note"', 'END $step exit=$rc"'),
}
DEFECT_CASES = {
    "no_check": ("fit_official", "Traceback (most recent call last):\nRuntimeError: x\n", 1),
    "accept_many": ("fit_official", MALFORMED["two_summaries"], 1),
    "accept_zero": ("fit_official", _out(FIT_LINE, 0), 1),
    "no_note": ("fit_official", _out(FIT_LINE, 0), 0),
}


@pytest.mark.parametrize("weak", sorted(WEAKENED))
def test_defect_weakened_chain_is_detected(tmp_path, weak):
    old, new = WEAKENED[weak]
    text = SCRIPT.read_text(encoding="utf-8-sig")
    assert text.count(old) == 1, weak                                   # la mutazione si applica davvero
    weak_script = tmp_path / "f11_chain_weak.ps1"
    weak_script.write_text(text.replace(old, new), encoding="utf-8-sig")
    chain = make_chain(tmp_path, script=weak_script)
    step, output, code = DEFECT_CASES[weak]
    res = chain["run"](codes={step: code}, outputs={step: output})
    with pytest.raises(AssertionError):
        if code == 1:
            _crash(chain, res, step)
        else:
            assert end_event(chain, step) == f"END {step} exit=0 run={RUN_ID} failed=0"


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
