"""
F10 passo 9a: impronta del codice nel registro dei file congelati (decisione (a) del passo 9, 2026-12-10; decisioni
dell'utente del 2026-12-11).

Impronta = albero git di ``HEAD:src`` + blob di ``HEAD`` dei file di ``frozen.CODE_FILES`` (``selected.yaml``,
``grid.yaml``, ``configs/analysis/tuning.yaml``, ``dev_machines.yaml``, ``datasets/smd.yaml``,
``requirements-lock.txt``). Coperti: indipendenza dai fine riga (stesso repository estratto con ``core.autocrlf``
false e true), cambiamento di ogni elemento, copia di lavoro modificata o con file non tracciati, file ignorati sotto
``src/`` (ammessi solo in ``__pycache__/``), validazione del blocco ``code``, ``verify`` con un registro completo, prove
di difetto. Repository git in ``tmp_path``; il repository vero non si tocca.
"""

import copy
import subprocess
from pathlib import Path

import pytest

from src.utils import frozen
from tests.fixtures import official as of
from tests.fixtures.code_freeze import ROOT, add_code, code_block
from tests.fixtures.git_repo import git, make_repo

SRC_FILE = "src/utils/frozen.py"


@pytest.fixture
def code_repo(tmp_path):
    root = make_repo(tmp_path / "code")
    with open(root / ".gitignore", "a", encoding="utf-8") as fh:
        fh.write("__pycache__/\n*.tmp\n")
    git(root, "add", ".gitignore")
    git(root, "commit", "-q", "-m", "ignora")
    add_code(root)
    return root


def _rev(root: Path, spec: str) -> str:
    return git(root, "rev-parse", spec).strip()


def _commit_change(root: Path, rel: str, text: str = "\n# modifica\n") -> None:
    with open(root / rel, "a", encoding="utf-8") as fh:
        fh.write(text)
    git(root, "add", "--", rel)
    git(root, "commit", "-q", "-m", f"modifica {rel}")


# ---------------------------------------------------------------- impronta
def test_code_files_are_the_approved_ones():
    assert frozen.CODE_TREE == "src"
    assert set(frozen.CODE_FILES) == {"configs/tuning/selected.yaml", "configs/tuning/grid.yaml",
                                      "configs/analysis/tuning.yaml", "configs/dev_machines.yaml",
                                      "configs/datasets/smd.yaml", "requirements-lock.txt"}
    assert list(frozen.CODE_FILES) == sorted(frozen.CODE_FILES)
    for rel in frozen.CODE_FILES:
        assert git(ROOT, "ls-files", "--", rel).strip() == rel          # tutti tracciati nel repository vero
    assert (ROOT / "src" / "cli.py").is_file()                            # punto d'ingresso dei comandi dentro src/


def test_fingerprint_equals_git_ids(code_repo):
    fp = frozen.code_fingerprint(code_repo)
    assert fp.src_tree == _rev(code_repo, "HEAD:src")
    assert dict(fp.files) == {f: _rev(code_repo, f"HEAD:{f}") for f in frozen.CODE_FILES}
    assert [f for f, _ in fp.files] == list(frozen.CODE_FILES)
    assert frozen.code_worktree_problems(code_repo) == []


def test_synthetic_copy_has_the_same_ids_as_the_real_repository(code_repo):
    """Controllo della copia: con src/ e i CODE_FILES puliti nel repository vero, stessi id di HEAD del vero."""
    if git(ROOT, "status", "--porcelain", "--", "src", *frozen.CODE_FILES).strip():
        pytest.skip("copia di lavoro del repository vero modificata sotto src/ o nei CODE_FILES")
    assert frozen.code_fingerprint(code_repo) == frozen.code_fingerprint(ROOT)


def test_fingerprint_does_not_depend_on_line_endings(code_repo, tmp_path):
    """Stesso commit estratto con core.autocrlf false (LF) e true (CRLF su Windows): stessa impronta, copia pulita."""
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for dst, auto in ((lf, "false"), (crlf, "true")):
        subprocess.run(["git", "-c", f"core.autocrlf={auto}", "clone", "-q", "--config", f"core.autocrlf={auto}",
                        str(code_repo), str(dst)], check=True, capture_output=True)
    lf_bytes, crlf_bytes = (d.joinpath(SRC_FILE).read_bytes() for d in (lf, crlf))
    assert b"\r\n" not in lf_bytes
    if b"\r\n" not in crlf_bytes:                   # su Windows autocrlf=true scrive CRLF; altrove lo forziamo
        (crlf / SRC_FILE).write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
        git(crlf, "config", "core.autocrlf", "true")
    assert b"\r\n" in (crlf / SRC_FILE).read_bytes()
    assert frozen.code_fingerprint(lf) == frozen.code_fingerprint(crlf) == frozen.code_fingerprint(code_repo)
    assert frozen.code_worktree_problems(crlf) == []


@pytest.mark.parametrize("rel", [SRC_FILE, "src/cli.py", *frozen.CODE_FILES])
def test_committed_change_of_any_element_changes_the_fingerprint(code_repo, rel):
    before = frozen.code_fingerprint(code_repo)
    _commit_change(code_repo, rel)
    diff = frozen.code_differences(code_repo, before)
    want = "code.src_tree" if rel.startswith("src/") else f"code.files[{rel}]"
    assert len(diff) == 1 and diff[0].startswith(want)


def test_change_outside_the_fingerprint_does_not_change_it(code_repo):
    before = frozen.code_fingerprint(code_repo)
    _commit_change(code_repo, "tracked.txt")
    assert frozen.code_differences(code_repo, before) == []


def test_new_file_in_src_changes_the_tree(code_repo):
    before = frozen.code_fingerprint(code_repo)
    (code_repo / "src" / "extra.py").write_text("X = 1\n", encoding="utf-8")
    git(code_repo, "add", "src/extra.py")
    git(code_repo, "commit", "-q", "-m", "nuovo modulo")
    assert frozen.code_differences(code_repo, before)[0].startswith("code.src_tree")


def test_missing_element_or_not_a_repository_is_an_error(code_repo, tmp_path):
    git(code_repo, "rm", "-q", "--", "configs/dev_machines.yaml")
    git(code_repo, "commit", "-q", "-m", "rimosso")
    with pytest.raises(frozen.FrozenError, match="dev_machines.yaml assente"):
        frozen.code_fingerprint(code_repo)
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(frozen.FrozenError, match="repository git"):
        frozen.code_fingerprint(plain)
    with pytest.raises(frozen.FrozenError, match="radice"):
        frozen.code_fingerprint(code_repo / "src")


# ---------------------------------------------------------------- copia di lavoro
def _worktree(root):
    return frozen.code_worktree_problems(root)


def test_uncommitted_change_in_src_or_code_file_is_a_problem(code_repo):
    (code_repo / SRC_FILE).write_text("# cambiato\n", encoding="utf-8")
    assert any("modifica non committata" in p and SRC_FILE in p for p in _worktree(code_repo))
    git(code_repo, "checkout", "--", SRC_FILE)
    assert _worktree(code_repo) == []
    (code_repo / "configs/tuning/grid.yaml").write_text("x: 1\n", encoding="utf-8")
    assert any("grid.yaml" in p for p in _worktree(code_repo))


def test_untracked_file_in_src_is_a_problem(code_repo):
    (code_repo / "src" / "new_module.py").write_text("X = 1\n", encoding="utf-8")
    assert any("src/new_module.py" in p for p in _worktree(code_repo))


def test_ignored_file_in_src_is_a_problem_outside_pycache(code_repo):
    cache = code_repo / "src" / "utils" / "__pycache__"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "frozen.cpython-313.pyc").write_bytes(b"\0")
    assert _worktree(code_repo) == []                                     # __pycache__ ammesso
    (code_repo / "src" / "utils" / "shadow.tmp").write_text("x\n", encoding="utf-8")
    problems = _worktree(code_repo)
    assert len(problems) == 1 and "file ignorato" in problems[0] and "src/utils/shadow.tmp" in problems[0]


def test_ignored_python_module_in_src_is_a_problem(code_repo):
    with open(code_repo / ".gitignore", "a", encoding="utf-8") as fh:
        fh.write("src/utils/local_*.py\n")
    git(code_repo, "add", ".gitignore")
    git(code_repo, "commit", "-q", "-m", "ignora moduli locali")
    (code_repo / "src" / "utils" / "local_patch.py").write_text("X = 1\n", encoding="utf-8")
    assert any("local_patch.py" in p for p in _worktree(code_repo))


def test_changes_outside_src_and_code_files_are_not_a_problem(code_repo):
    (code_repo / "tracked.txt").write_text("v2\n", encoding="utf-8")
    (code_repo / "notes.md").write_text("x\n", encoding="utf-8")
    assert _worktree(code_repo) == []


# ---------------------------------------------------------------- validazione del registro
def _empty(**kw):
    return dict({"format": 2, "complete": False, "code": None, "experiments": [], "stats_plan": None}, **kw)


def _code(**files):
    return {"src_tree": "a" * 40, "files": dict({f: "b" * 40 for f in frozen.CODE_FILES}, **files)}


def test_registry_format_2_with_null_code_parses():
    reg = frozen.parse_registry(_empty())
    assert reg.code is None and frozen.as_dict(reg) == _empty()


def test_code_block_parses_and_round_trips():
    reg = frozen.parse_registry(_empty(code=_code()))
    assert reg.code.src_tree == "a" * 40 and [f for f, _ in reg.code.files] == list(frozen.CODE_FILES)
    assert frozen.as_dict(reg)["code"] == _code()
    assert frozen.parse_registry(_empty(code={"src_tree": "c" * 64, "files": _code()["files"]})).code


BAD_CODE = {
    "format_1": lambda d: d.update(format=1),
    "missing_code_key": lambda d: d.pop("code"),
    "code_not_a_map": lambda d: d.update(code="x"),
    "code_unknown_key": lambda d: d["code"].update(extra=1),
    "code_missing_src_tree": lambda d: d["code"].pop("src_tree"),
    "short_src_tree": lambda d: d["code"].update(src_tree="a" * 39),
    "uppercase_id": lambda d: d["code"]["files"].update({"requirements-lock.txt": "B" * 40}),
    "missing_file": lambda d: d["code"]["files"].pop("configs/dev_machines.yaml"),
    "unknown_file": lambda d: d["code"]["files"].update({"main.py": "b" * 40}),
    "files_not_a_map": lambda d: d["code"].update(files=["x"]),
}


@pytest.mark.parametrize("case", sorted(BAD_CODE))
def test_malformed_code_block_is_refused(case):
    d = _empty(code=_code())
    frozen.parse_registry(copy.deepcopy(d))                               # controllo: la base è valida
    BAD_CODE[case](d)
    with pytest.raises(frozen.FrozenError):
        frozen.parse_registry(d)


# ---------------------------------------------------------------- verify con un registro completo
@pytest.fixture
def official_env(tmp_path, monkeypatch):
    env = of.build_repo(tmp_path / "repo")
    monkeypatch.chdir(env["root"])
    return env


@pytest.fixture
def official_repo(official_env):
    return official_env["root"]


def test_complete_registry_contains_the_code_of_head(official_repo):
    reg = frozen.verify(official_repo)
    assert reg.code == frozen.code_fingerprint(official_repo)


def test_complete_registry_without_code_is_refused(official_repo):
    raw = frozen.as_dict(frozen.load_registry(official_repo))
    raw["code"] = None
    of.write_yaml(frozen.registry_path(official_repo), raw)
    with pytest.raises(frozen.FrozenError, match="blocco code"):
        frozen.verify(official_repo)


@pytest.mark.parametrize("rel", [SRC_FILE, "configs/tuning/selected.yaml", "requirements-lock.txt"])
def test_verify_refuses_code_committed_after_the_freeze(official_repo, rel):
    _commit_change(official_repo, rel)
    with pytest.raises(frozen.FrozenError, match="code.(src_tree|files)"):
        frozen.verify(official_repo)


def test_verify_refuses_dirty_or_ignored_code(official_repo):
    (official_repo / SRC_FILE).write_text("# cambiato\n", encoding="utf-8")
    with pytest.raises(frozen.FrozenError, match="modifica non committata"):
        frozen.verify(official_repo)
    git(official_repo, "checkout", "--", SRC_FILE)
    frozen.verify(official_repo)
    with open(official_repo / ".gitignore", "a", encoding="utf-8") as fh:
        fh.write("*.tmp\n")
    of.commit(official_repo, "ignora tmp")
    frozen.verify(official_repo)
    (official_repo / "src" / "x.tmp").write_text("x\n", encoding="utf-8")
    with pytest.raises(frozen.FrozenError, match="file ignorato"):
        frozen.verify(official_repo)


def test_defect_registered_code_with_a_wrong_id_is_detected(official_repo):
    raw = frozen.as_dict(frozen.load_registry(official_repo))
    raw["code"]["files"]["configs/datasets/smd.yaml"] = "0" * 40
    of.write_yaml(frozen.registry_path(official_repo), raw)
    of.commit(official_repo, "difetto")
    with pytest.raises(frozen.FrozenError, match=r"code.files\[configs/datasets/smd.yaml\]"):
        frozen.verify(official_repo)


def test_official_stages_are_refused_when_code_changed_after_freeze(official_env):
    """fit, analyze e stats official si fermano prima di scrivere: l'impronta entra nel controllo d'avvio."""
    from src.pipeline import analyze as an
    from src.pipeline import fit as fitmod
    from src.stats import run as rn
    root = official_env["root"]
    _commit_change(root, SRC_FILE)
    kw = {"datasets_dir": official_env["datasets_dir"], "repo_root": root}
    with pytest.raises(frozen.FrozenError, match="code.src_tree"):
        fitmod.run_fit(official_env["exp"], **kw)
    with pytest.raises(frozen.FrozenError, match="code.src_tree"):
        an.run_analysis(official_env["exp"], official_env["plan"], **kw)
    with pytest.raises(frozen.FrozenError, match="code.src_tree"):
        rn.run_stats(official_env["stats"], [(official_env["exp"], "0" * 12), (official_env["exp_tau0"], "1" * 12)],
                     **kw)
    assert not (root / "store").exists()
