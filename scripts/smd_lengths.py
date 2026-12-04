"""
Lunghezze di train e test per macchina (controllo descrittivo per il capitolo 3; fonte di ``docs/smd_lunghezze.md``).

    python scripts/smd_lengths.py --out reports_local/smd_lengths

Sola lettura. Legge lo spec del dataset (``configs/datasets/smd.yaml``, D-58) e il file dev/eval tramite
``build_manifest`` (inventario: elenca i nomi dei file, non li apre; hash non calcolati) e conta le righe di
``train/<m>.txt`` e ``test/<m>.txt`` con ``src.planning.cost.count_lines`` (stessa lettura del passo 8 di F9).
**Non apre mai** i file di label (``test_label/``, ``interpretation_label/``) e non carica valori.
Confronta le somme con i totali dichiarati nel README di OmniAnomaly (default di ``--ref-train`` / ``--ref-test``).

Uscite in una cartella nuova (mai sovrascritta): ``lengths.csv``, ``summary.json``, ``report.md``.
Codici di uscita: 0 fatto; 1 controllo |test − train| ≤ ``max_len_diff`` fallito (D-32, D-58); 2 argomenti non
validi o cartella di uscita già esistente. Una differenza dai totali del README si riporta, non cambia il codice.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import build_manifest, expected_relpaths, load_dataset_spec  # noqa: E402
from src.planning.cost import count_lines  # noqa: E402
from src.utils.config import load_yaml_strict  # noqa: E402
from src.utils.provenance import git_state  # noqa: E402

DEFAULT_SPEC = ROOT / "configs" / "datasets" / "smd.yaml"
BASE_CONFIG = ROOT / "configs" / "base.yaml"
# Totali dichiarati nel README di OmniAnomaly (sezione su SMD): "708,405 training points", "708,420 testing points".
README_TRAIN = 708_405
README_TEST = 708_420


def default_data_dir() -> Path:
    """``data.data_dir`` di ``configs/base.yaml``, relativo alla radice del repository."""
    return ROOT / load_yaml_strict(BASE_CONFIG)["data"]["data_dir"]


def machine_lengths(spec_path, data_dir) -> pd.DataFrame:
    """Una riga per macchina, nell'ordine dello spec: gruppo, ruolo, righe di train e test, differenza test − train."""
    spec = load_dataset_spec(spec_path)
    man = build_manifest(spec, data_dir)
    rows = []
    for m in man.machines():
        rel = expected_relpaths(spec, m)
        n_train = count_lines(man.root / rel["train"])
        n_test = count_lines(man.root / rel["test"])
        rows.append({"machine": m, "group": man.group_of(m), "role": man.role_of(m),
                     "n_train": n_train, "n_test": n_test, "diff": n_test - n_train})
    return pd.DataFrame(rows)


def _stats(df: pd.DataFrame, col: str) -> dict:
    lo, hi = int(df[col].min()), int(df[col].max())
    mins = df.loc[df[col] == lo, "machine"].tolist()
    maxs = df.loc[df[col] == hi, "machine"].tolist()
    return {"min": lo, "min_machine": mins[0], "min_machines": mins, "max": hi, "max_machine": maxs[0],
            "max_machines": maxs, "mean": float(df[col].mean()), "median": float(df[col].median())}


def summarize(df: pd.DataFrame, max_len_diff, ref_train: int, ref_test: int) -> dict:
    sum_train, sum_test = int(df["n_train"].sum()), int(df["n_test"].sum())
    abs_diff = df["diff"].abs()
    failures = [] if max_len_diff is None else df.loc[abs_diff > max_len_diff, "machine"].tolist()
    groups = []
    for g, sub in df.groupby("group", sort=False):
        groups.append({"group": g, "n_machines": int(len(sub)), "sum_train": int(sub["n_train"].sum()),
                       "sum_test": int(sub["n_test"].sum())})
    return {
        "n_machines": int(len(df)), "sum_train": sum_train, "sum_test": sum_test,
        "ref_train": ref_train, "ref_test": ref_test,
        "ref_train_equal": sum_train == ref_train, "ref_test_equal": sum_test == ref_test,
        "ref_train_delta": sum_train - ref_train, "ref_test_delta": sum_test - ref_test,
        "stats": {"n_train": _stats(df, "n_train"), "n_test": _stats(df, "n_test")},
        "diff_counts": {str(k): int(v) for k, v in df["diff"].value_counts().sort_index().items()},
        "max_abs_diff": int(abs_diff.max()), "max_len_diff": max_len_diff,
        "len_check_ok": not failures, "len_check_failures": failures,
        "groups": groups, "roles": {str(k): int(v) for k, v in df["role"].value_counts().sort_index().items()},
    }


def _n(x) -> str:
    """Numero in formato italiano (punto per le migliaia, virgola decimale)."""
    if float(x).is_integer():
        return f"{int(x):,}".replace(",", ".")
    return f"{x:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def report_markdown(df: pd.DataFrame, sm: dict) -> str:
    yn = {True: "sì", False: "no"}
    out = ["| macchina | gruppo | ruolo | righe train | righe test | test − train |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        out.append(f"| {r['machine']} | {r['group']} | {r['role']} | {_n(r['n_train'])} | {_n(r['n_test'])} | "
                   f"{int(r['diff']):+d} |")
    out += ["", f"Somme su {sm['n_machines']} macchine: train {_n(sm['sum_train'])} (README {_n(sm['ref_train'])}, "
            f"uguale: {yn[sm['ref_train_equal']]}, Δ {sm['ref_train_delta']:+d}); test {_n(sm['sum_test'])} "
            f"(README {_n(sm['ref_test'])}, uguale: {yn[sm['ref_test_equal']]}, Δ {sm['ref_test_delta']:+d}).", "",
            "| parte | minimo | macchina | massimo | macchina | media | mediana |", "|---|---|---|---|---|---|---|"]
    for col, name in (("n_train", "train"), ("n_test", "test")):
        s = sm["stats"][col]
        out.append(f"| {name} | {_n(s['min'])} | {', '.join(s['min_machines'])} | {_n(s['max'])} | "
                   f"{', '.join(s['max_machines'])} | {_n(round(s['mean'], 1))} | {_n(s['median'])} |")
    out += ["", f"|test − train| massimo: {sm['max_abs_diff']} (soglia dello spec {sm['max_len_diff']}); "
            f"controllo superato: {yn[sm['len_check_ok']]}; distribuzione di test − train: {sm['diff_counts']}.", "",
            "| gruppo | macchine | somma train | somma test |", "|---|---|---|---|"]
    for g in sm["groups"]:
        out.append(f"| {g['group']} | {g['n_machines']} | {_n(g['sum_train'])} | {_n(g['sum_test'])} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--data-dir", default=None, help="default: data.data_dir di configs/base.yaml")
    ap.add_argument("--out", required=True, help="cartella nuova")
    ap.add_argument("--ref-train", type=int, default=README_TRAIN)
    ap.add_argument("--ref-test", type=int, default=README_TEST)
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"[ERRORE] la cartella di uscita esiste già: {out}", file=sys.stderr)
        return 2
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    spec = load_dataset_spec(args.spec)
    df = machine_lengths(args.spec, data_dir)
    sm = summarize(df, spec.max_len_diff, args.ref_train, args.ref_test)
    git = git_state(ROOT)
    sm["provenance"] = {"commit": git.get("commit"), "dirty": git.get("dirty"), "spec": str(args.spec),
                        "data_dir": str(data_dir), "script": "scripts/smd_lengths.py"}

    out.mkdir(parents=True)
    df.to_csv(out / "lengths.csv", index=False)
    (out / "summary.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False), encoding="utf-8")
    md = report_markdown(df, sm)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    if not sm["len_check_ok"]:
        print(f"[ERRORE] |test − train| > {spec.max_len_diff}: {sm['len_check_failures']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
