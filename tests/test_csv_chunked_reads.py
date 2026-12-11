"""F10 passo 8d-bis: letture CSV a pezzi senza tipi misti.

Con ``low_memory=True`` (default) il parser C di pandas inferisce i tipi a pezzi; se un pezzo vede solo testo e un
altro solo vuoti (o un intero e poi testo) la colonna esce ``object`` con un ``DtypeWarning`` e, nei casi peggiori,
con tipi Python diversi da quelli della lettura in un colpo solo. Qui, su tabelle abbastanza larghe e lunghe da
attivare la lettura a pezzi (verificato da una guardia), ogni lettore di ``src/`` deve dare lo stesso risultato
della lettura non a pezzi e nessun ``DtypeWarning``."""

import gzip
import io
import warnings

import pandas as pd
import pytest
from pandas.errors import DtypeWarning

from src.pipeline import table_schema as ts
from src.reporting import source

N_ROWS = 60_000          # con ~30 colonne il parser legge a pezzi (guardia in ogni test)
N_PAD = 28


def _chunked_read_warns(data: bytes) -> bool:
    """Guardia: la lettura di default (a pezzi) sugli stessi byte produce davvero il DtypeWarning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""])
    return any(issubclass(x.category, DtypeWarning) for x in w)


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), mtime=0)


# ---------------------------------------------------------------- report: tabelle di stats (source.py)
def _stats_like_table() -> str:
    """Tabella larga come ``machine_table``: ``delay_status`` testo nella prima metà e vuoto nella seconda,
    una colonna con interi e poi testo, un bool che poi diventa vuoto."""
    half = N_ROWS // 2
    df = pd.DataFrame({f"c{j}": ["x"] * N_ROWS for j in range(N_PAD)})
    df["value_mean"] = [0.1 * (i % 10) for i in range(N_ROWS)]
    df["delay_status"] = ["defined"] * half + [""] * half
    df["config_id"] = ["1"] * half + ["cfg_a"] * half
    df["flag"] = ["True"] * half + [""] * half
    return df.to_csv(index=False, lineterminator="\n")


def test_report_table_reader_is_not_chunked():
    text = _stats_like_table()
    assert _chunked_read_warns(text.encode("utf-8")), "tabella troppo piccola: la lettura non va a pezzi"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DtypeWarning)
        got = source._table(_gz(text))
    ref = pd.read_csv(io.StringIO(text), float_precision="round_trip", keep_default_na=False, na_values=[""],
                      low_memory=False)
    pd.testing.assert_frame_equal(got, ref)
    # stessi tipi Python valore per valore (a pezzi config_id mescolerebbe int e str)
    for c in ("delay_status", "config_id", "flag"):
        assert got[c].map(type).equals(ref[c].map(type)), c


# ---------------------------------------------------------------- stats: tabelle di analisi (table_schema.py)
def _big_fits(n: int = N_ROWS) -> pd.DataFrame:
    """Prima metà dei fit complete (nonfinite_loss True/False), seconda metà failed (nonfinite_loss nullo):
    in ordine di fit_key il bool nullabile passa da valori a soli vuoti tra un pezzo e l'altro."""
    half = n // 2
    rows = []
    for i in range(n):
        ok = i < half
        rows.append({
            "fit_key": f"{i:020x}", "dataset": "smd", "machine": "machine-9-1", "model": "conv_autoencoder",
            "config_id": "c1", "seed": 42, "deterministic": False, "split_mode": "split3",
            "status": "complete" if ok else "failed",
            "best_epoch": 3 if ok else None, "stopped_epoch": 8 if ok else None, "n_components": None,
            "fit_sec": 1.5 if ok else None, "n_fit_windows": 300 if ok else None,
            "n_es_windows": 80 if ok else None, "n_cal_windows": 381 if ok else None,
            "error": None if ok else "ValueError: x",
            "nonfinite_loss": bool(i % 2) if ok else None,
            "n_nonfinite_cal": 0 if ok else None, "n_nonfinite_test": 3 if ok else None,
        })
    return pd.DataFrame(rows).astype({
        "best_epoch": "Int64", "stopped_epoch": "Int64", "n_components": "Int64", "n_fit_windows": "Int64",
        "n_es_windows": "Int64", "n_cal_windows": "Int64", "fit_sec": "float64", "nonfinite_loss": "boolean",
        "n_nonfinite_cal": "Int64", "n_nonfinite_test": "Int64"})


def test_analysis_table_reader_has_explicit_types_for_bool(tmp_path):
    df = ts.validate(_big_fits(), "fits")
    data = ts.to_csv_gz_bytes(df, "fits")
    assert _chunked_read_warns(gzip.decompress(data)), "tabella troppo piccola: la lettura non va a pezzi"
    path = tmp_path / "fits.csv.gz"
    path.write_bytes(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DtypeWarning)
        back = ts.read_csv_gz(path, "fits")
    pd.testing.assert_frame_equal(back, df)


@pytest.mark.parametrize("table", sorted(ts.TABLES))
def test_every_schema_column_has_an_explicit_dtype(table):
    """Nessuna colonna delle tabelle della pipeline resta all'inferenza di pandas."""
    assert set(ts.read_dtypes(table)) == set(ts.columns(table))
