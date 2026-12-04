"""
Lunghezze di train e test per macchina (``scripts/smd_lengths.py``, controllo descrittivo per il capitolo 3).

Dati sintetici in ``tmp_path`` (D-16): spec e file dev/eval finti, conteggio di sole righe, nessuna apertura dei file
in ``test_label/`` (né di altri file di label), somme, riepiloghi, controllo |test − train| ≤ ``max_len_diff``,
confronto con i totali di riferimento e rifiuto di una cartella di uscita esistente.
"""

import builtins
import importlib.util
import io
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# macchina -> (gruppo, ruolo, righe train, righe test)
MACHINES = {
    "m-1-1": ("1", "dev", 12, 12),
    "m-1-2": ("1", "eval", 10, 11),
    "m-2-1": ("2", "eval", 15, 14),
    "m-2-2": ("2", "dev", 7, 7),
    "m-2-3": ("2", "eval", 15, 15),
}


def _script():
    spec = importlib.util.spec_from_file_location("smd_lengths", ROOT / "scripts" / "smd_lengths.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make(tmp_path, machines=MACHINES, trailing_newline=True):
    data = tmp_path / "data"
    for sub in ("train", "test", "test_label", "interpretation_label"):
        (data / sub).mkdir(parents=True)
    groups, roles = {}, {"dev": [], "eval": []}
    for m, (g, r, n_tr, n_te) in machines.items():
        groups.setdefault(g, []).append(m)
        roles[r].append(m)
        for sub, n in (("train", n_tr), ("test", n_te)):
            body = "\n".join(["0.1,0.2"] * n) + ("\n" if trailing_newline else "")
            (data / sub / f"{m}.txt").write_text(body, encoding="utf-8")
        (data / "test_label" / f"{m}.txt").write_text("0\n" * n_te, encoding="utf-8")
        (data / "interpretation_label" / f"{m}.txt").write_text("1-2:1\n", encoding="utf-8")
    (tmp_path / "split.yaml").write_text(yaml.safe_dump(roles), encoding="utf-8")
    spec = {"name": "toy", "layout": "smd_txt", "n_features": 2, "max_len_diff": 1, "value_range": [0.0, 1.0],
            "label_values": [0, 1], "split_file": "split.yaml", "hashes_file": None, "groups": groups}
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    return tmp_path / "toy.yaml", data


@pytest.fixture
def no_label_reads(monkeypatch):
    """Da armare dopo aver scritto i dati: registra ogni file aperto con ``open``/``io.open`` e fallisce se è un
    file di label."""
    opened = []
    real_open = builtins.open

    def guarded(file, *a, **k):
        p = Path(file) if isinstance(file, (str, Path)) else None
        if p is not None:
            opened.append(p)
            if "test_label" in p.parts or "interpretation_label" in p.parts:
                raise AssertionError(f"file di label aperto: {p}")
        return real_open(file, *a, **k)

    def arm():
        monkeypatch.setattr(builtins, "open", guarded)
        monkeypatch.setattr(io, "open", guarded)
        return opened

    return arm


def test_lengths_table_counts_rows_without_reading_labels(tmp_path, no_label_reads):
    s = _script()
    spec_path, data = _make(tmp_path)
    opened = no_label_reads()
    df = s.machine_lengths(spec_path, data)
    assert list(df["machine"]) == list(MACHINES)
    for _, row in df.iterrows():
        g, r, n_tr, n_te = MACHINES[row["machine"]]
        assert (row["group"], row["role"], row["n_train"], row["n_test"]) == (g, r, n_tr, n_te)
        assert row["diff"] == n_te - n_tr
    assert any("train" in p.parts for p in opened)


def test_count_without_trailing_newline(tmp_path, no_label_reads):
    s = _script()
    spec_path, data = _make(tmp_path, trailing_newline=False)
    no_label_reads()
    df = s.machine_lengths(spec_path, data)
    assert list(df["n_train"]) == [v[2] for v in MACHINES.values()]


def test_summaries(tmp_path):
    s = _script()
    spec_path, data = _make(tmp_path)
    df = s.machine_lengths(spec_path, data)
    sm = s.summarize(df, max_len_diff=1, ref_train=59, ref_test=60)
    assert sm["sum_train"] == 59 and sm["sum_test"] == 59
    assert sm["ref_train_equal"] and not sm["ref_test_equal"]
    assert sm["ref_test_delta"] == -1
    tr = sm["stats"]["n_train"]
    assert (tr["min"], tr["min_machine"], tr["max"]) == (7, "m-2-2", 15)
    assert tr["max_machines"] == ["m-2-1", "m-2-3"]          # pari merito: tutte riportate
    assert tr["mean"] == pytest.approx(59 / 5) and tr["median"] == 12
    assert sm["max_abs_diff"] == 1 and sm["len_check_ok"]
    grp = {r["group"]: (r["n_machines"], r["sum_train"], r["sum_test"]) for r in sm["groups"]}
    assert grp == {"1": (2, 22, 23), "2": (3, 37, 36)}
    assert sm["roles"] == {"dev": 2, "eval": 3}


def test_length_check_fails_when_diff_exceeds_spec(tmp_path):
    s = _script()
    bad = dict(MACHINES, **{"m-1-2": ("1", "eval", 10, 13)})
    spec_path, data = _make(tmp_path, machines=bad)
    sm = s.summarize(s.machine_lengths(spec_path, data), max_len_diff=1, ref_train=0, ref_test=0)
    assert not sm["len_check_ok"] and sm["len_check_failures"] == ["m-1-2"]


def test_main_writes_new_folder_and_refuses_existing(tmp_path, no_label_reads):
    s = _script()
    spec_path, data = _make(tmp_path)
    no_label_reads()
    out = tmp_path / "out"
    args = ["--spec", str(spec_path), "--data-dir", str(data), "--out", str(out),
            "--ref-train", "59", "--ref-test", "59"]
    assert s.main(args) == 0
    assert (out / "lengths.csv").is_file() and (out / "summary.json").is_file() and (out / "report.md").is_file()
    before = (out / "lengths.csv").read_bytes()
    assert s.main(args) == 2
    assert (out / "lengths.csv").read_bytes() == before


def test_main_exit_1_on_structural_failure(tmp_path):
    s = _script()
    bad = dict(MACHINES, **{"m-1-2": ("1", "eval", 10, 13)})
    spec_path, data = _make(tmp_path, machines=bad)
    assert s.main(["--spec", str(spec_path), "--data-dir", str(data), "--out", str(tmp_path / "o"),
                   "--ref-train", "0", "--ref-test", "0"]) == 1
