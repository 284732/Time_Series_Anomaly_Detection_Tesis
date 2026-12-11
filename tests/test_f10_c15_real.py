"""
F10 passo 9a: controllo C15 (storia di cal sufficiente per le soglie mobili, D-72) sulle 22 macchine di valutazione
prima del lancio di F11 (decisione (c) del passo 9, 2026-12-10).

Legge **solo il numero di righe** di ``train/<m>.txt`` e ``test/<m>.txt`` (``src.planning.cost.count_lines``, come
``scripts/smd_lengths.py``): nessun valore, nessuna label. Poi applica lo stesso calcolo del controllo preliminare di
``analyze`` (``segment_bounds`` → ``thresholds.check_history``) con la config ``official`` e il piano di analisi
ufficiale (W, step, split e livelli ``n_past`` letti dai file, non scritti qui).

Il test sui dati reali ha il marcatore ``real_data`` (D-62): lo lancia l'utente con
``pytest -q --real-data -m real_data tests/test_f10_c15_real.py``. Gli altri test usano file sintetici in ``tmp_path``.
"""

import builtins
import io
from pathlib import Path

import pytest

from src.data.manifest import build_manifest, expected_relpaths, load_dataset_spec
from src.data.segments import segment_bounds
from src.evaluation import thresholds as th
from src.planning.cost import count_lines
from src.utils import analysis_plan as ap
from src.utils import frozen
from src.utils.config import load_yaml_strict

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/experiments/official/official.yaml"
PLAN = "configs/analysis/official.yaml"
SPEC = ROOT / "configs" / "datasets" / "smd.yaml"
LABEL_DIRS = ("test_label", "interpretation_label")


def c15_failures(lengths, cfg, plan):
    """Stesso calcolo del controllo preliminare di ``analyze`` (``src/pipeline/analyze.py``), dalle sole lunghezze.
    Restituisce (righe di errore, numero di controlli fatti)."""
    failures, n_checks = [], 0
    for m, (n_train, n_test) in lengths.items():
        try:
            sg = segment_bounds(n_train, n_test, cfg.split, cfg.windows.window_size)
        except ValueError as exc:
            failures.append(f"{m}: {exc}")
            continue
        for policy, levels in ((th.ROLL_QUANTILE, plan.roll_quantile), (th.ROLL_ROBUST_Z, plan.roll_robust_z)):
            for _, n_past in levels:
                n_checks += 1
                try:
                    th.check_history(policy, len(sg.cal), cfg.windows.window_size, cfg.windows.step, sg.mode, n_past)
                except th.ThresholdHistoryError as exc:
                    failures.append(f"{m} {policy} n_past={n_past}: {exc}")
    return failures, n_checks


def official():
    return frozen.load_experiment(ROOT, ROOT / CONFIG), ap.load_analysis_plan(ROOT / PLAN)


@pytest.fixture
def no_label_reads(monkeypatch):
    """Registra i file aperti e fallisce se è un file di label (armato dopo aver scritto i dati sintetici)."""
    opened = []
    real_open = builtins.open

    def guarded(file, *a, **k):
        if isinstance(file, (str, Path)):
            p = Path(file)
            opened.append(p)
            if any(d in p.parts for d in LABEL_DIRS):
                raise AssertionError(f"file di label aperto: {p}")
        return real_open(file, *a, **k)

    def arm():
        monkeypatch.setattr(builtins, "open", guarded)
        monkeypatch.setattr(io, "open", guarded)
        return opened
    return arm


# ---------------------------------------------------------------- dati reali (D-62)
@pytest.mark.real_data
def test_c15_holds_on_the_22_eval_machines(no_label_reads):
    cfg, plan = official()
    spec = load_dataset_spec(SPEC)
    man = build_manifest(spec, ROOT / cfg.data.data_dir)       # inventario: elenca i nomi, non apre i file
    machines = list(cfg.data.machines)
    assert len(machines) == 22 and set(machines) == set(man.machines("eval"))
    assert not set(machines) & set(man.machines("dev"))
    opened = no_label_reads()
    lengths = {}
    for m in machines:
        rel = expected_relpaths(spec, m)
        lengths[m] = (count_lines(man.root / rel["train"]), count_lines(man.root / rel["test"]))
    assert {p.parent.name for p in opened} <= {"train", "test"} and len(opened) == 2 * len(machines)
    failures, n_checks = c15_failures(lengths, cfg, plan)
    assert n_checks == 22 * (len(plan.roll_quantile) + len(plan.roll_robust_z)) == 22 * 8
    assert failures == []
    shortest = min(n for n, _ in lengths.values())
    print(f"\nC15: 22 macchine eval, {n_checks} controlli superati; train più corto {shortest} righe")


# ---------------------------------------------------------------- dati sintetici
def _files(root: Path, lengths) -> dict:
    """Layout smd_txt minimo: una riga per istante, contenuto irrilevante (si contano solo le righe)."""
    out = {}
    for m, (n_tr, n_te) in lengths.items():
        for sub, n in (("train", n_tr), ("test", n_te)):
            (root / sub).mkdir(parents=True, exist_ok=True)
            (root / sub / f"{m}.txt").write_text("0\n" * n, encoding="utf-8")
        for sub in LABEL_DIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)
            (root / sub / f"{m}.txt").write_text("0\n", encoding="utf-8")
        out[m] = (root / "train" / f"{m}.txt", root / "test" / f"{m}.txt")
    return out


def test_official_plan_has_the_rolling_levels_of_d42():
    cfg, plan = official()
    assert sorted(n for _, n in plan.roll_quantile) == sorted(n for _, n in plan.roll_robust_z) == [720, 720, 1440, 1440]
    assert cfg.split.mode == "split3" and cfg.windows.window_size == 100 and cfg.windows.step == 1


def test_c15_counts_rows_only_and_passes_on_long_series(tmp_path, no_label_reads):
    cfg, plan = official()
    paths = _files(tmp_path, {"m-long": (23_687, 23_687), "m-longer": (28_743, 28_743)})
    opened = no_label_reads()
    lengths = {m: (count_lines(tr), count_lines(te)) for m, (tr, te) in paths.items()}
    assert lengths == {"m-long": (23_687, 23_687), "m-longer": (28_743, 28_743)}
    assert {p.parent.name for p in opened} == {"train", "test"}
    failures, n_checks = c15_failures(lengths, cfg, plan)
    assert failures == [] and n_checks == 16


def test_c15_agrees_with_analyze_at_the_boundary():
    """Prova di difetto e confine per roll_quantile (score validi di cal = len(cal) − (W − 1), formula indipendente):
    con la cal più corta che dà 1440 score validi il controllo n_past = 1440 passa, con una riga in meno no; i
    livelli 720 passano in entrambi i casi."""
    cfg, plan = official()
    w = cfg.windows.window_size

    def n_valid(n_train):
        return len(segment_bounds(n_train, w, cfg.split, w).cal) - (w - 1)

    def rq_failures(n_train):
        return [f for f in c15_failures({"m": (n_train, w)}, cfg, plan)[0] if th.ROLL_QUANTILE in f]

    n = next(k for k in range(5_000, 12_000) if n_valid(k) >= 1440 and n_valid(k - 1) < 1440)
    assert rq_failures(n) == []
    bad = rq_failures(n - 1)
    assert len(bad) == 2 and all("n_past=1440" in f for f in bad)
    assert not [f for f in c15_failures({"m": (n - 1, w)}, cfg, plan)[0] if "n_past=720" in f]


def test_c15_reports_a_too_short_series():
    cfg, plan = official()
    failures, _ = c15_failures({"tiny": (300, 300)}, cfg, plan)
    assert len(failures) == 1 and failures[0].startswith("tiny:")


def test_real_data_test_is_skipped_by_default(request):
    """Senza --real-data il test sui dati reali non gira (D-62): nessuna lettura di dataset/ nella suite."""
    if request.config.getoption("--real-data"):
        pytest.skip("eseguito con --real-data")
    item = test_c15_holds_on_the_22_eval_machines
    assert any(m.name == "real_data" for m in getattr(item, "pytestmark", []))
    assert load_yaml_strict(SPEC)["name"] == "smd"
