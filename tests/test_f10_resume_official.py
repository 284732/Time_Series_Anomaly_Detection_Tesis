"""
F10 passo 9a: ripresa di un run ``kind: official`` dopo un arresto brusco (piano del passo 9, punto 5; richiesta
dell'utente del 2026-12-11).

Repository official sintetico (``tests/fixtures/official.py``, registro completo con l'impronta del codice), un fit
official vero, poi lo stato lasciato da un processo morto: lock con pid non attivo e cartella temporanea di una
scrittura interrotta. Coperti: ``fit`` rifiuta lo store bloccato; ``clean-tmp --break-stale-lock`` con la config
official e albero pulito rompe il lock, pulisce ``tmp/`` e lo annota nel registro del run; il rilancio riusa i fit
official completi e rifà quelli ``failed`` (comportamento accettato e da dichiarare, decisione 4 del 2026-12-11).
"""

import json
import os
import socket
import subprocess
import sys
import uuid

import pytest

from src import cli
from src.models import registry
from src.pipeline import fit as fitmod
from src.pipeline.store import Store, StoreLocked
from src.utils import provenance
from tests.fixtures import official as of
from tests.fixtures.git_repo import git

STORE = "store"


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = of.build_repo(tmp_path / "repo")
    monkeypatch.chdir(e["root"])
    monkeypatch.setattr(cli, "REPO_ROOT", e["root"])       # in produzione REPO_ROOT è la radice del repository
    return e


def _fit(env):
    return fitmod.run_fit(env["exp"], datasets_dir=env["datasets_dir"], repo_root=env["root"])


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _crash_leftovers(store: Store) -> dict:
    """Stato di un processo morto durante un fit: lock con pid non attivo, scrittura interrotta in tmp/."""
    lock = {"pid": _dead_pid(), "host": socket.gethostname(), "started_utc": provenance.utc_now(),
            "run_id": "20261214T200000-deadbeef", "nonce": uuid.uuid4().hex}
    store.lock_path.write_text(json.dumps(lock, sort_keys=True), encoding="utf-8")
    partial = store.root / "tmp" / uuid.uuid4().hex
    partial.mkdir(parents=True)
    (partial / "residuals.npz").write_bytes(b"incompleto")
    return lock


def test_clean_tmp_breaks_a_stale_lock_with_an_official_config_and_the_rerun_reuses_fits(env, capsys):
    first = _fit(env)
    assert first.counts["fitted"] == 1 and first.counts["failed"] == 0
    store = Store(env["root"] / STORE)
    fits_before = sorted(p.name for p in (store.root / "fits").iterdir())
    lock = _crash_leftovers(store)
    assert git(env["root"], "status", "--porcelain").strip() == ""          # store ignorato: albero pulito

    with pytest.raises(StoreLocked):                                       # rilancio senza pulizia: rifiutato
        _fit(env)
    assert cli.main(["fit", of.EXP["official"], "--datasets-dir", str(env["datasets_dir"])]) == cli.EXIT_LOCKED
    assert cli.main(["clean-tmp", of.EXP["official"]]) == cli.EXIT_LOCKED          # senza il flag: no
    assert "--break-stale-lock" in capsys.readouterr().err

    rows_before = len(store.read_registry())
    assert cli.main(["clean-tmp", of.EXP["official"], "--break-stale-lock"]) == cli.EXIT_OK
    assert not store.lock_path.exists() and list((store.root / "tmp").iterdir()) == []
    rows = store.read_registry()[rows_before:]
    assert [(r["stage"], r["status"], r["kind"], r["dirty"]) for r in rows] == \
        [("clean-tmp", "started", "official", "false"), ("clean-tmp", "completed", "official", "false")]
    assert json.loads(rows[0]["note"].split(": ", 1)[1]) == lock
    assert sorted(p.name for p in (store.root / "fits").iterdir()) == fits_before      # fit intatti

    again = _fit(env)                                                      # ripresa: fit completi riusati
    assert again.counts["skipped"] == 1 and again.counts["fitted"] == 0


def test_rerun_redoes_failed_official_fits(env, monkeypatch):
    cls = registry.get("input_norm")
    real_fit = cls.fit

    def broken(self, *a, **k):
        raise RuntimeError("guasto simulato")
    monkeypatch.setattr(cls, "fit", broken)
    first = _fit(env)
    assert first.counts["failed"] == 1
    store = Store(env["root"] / STORE)
    key = first.rows[0]["fit_key"]
    assert store.read_meta(key)["status"] == "failed"
    monkeypatch.setattr(cls, "fit", real_fit)
    again = _fit(env)                                                      # il rilancio rifà il fit failed
    assert again.counts["fitted"] == 1 and store.read_meta(key)["status"] == "complete"
    assert store.read_meta(key)["created_by"]["kind"] == "official"
