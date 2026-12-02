"""
Fixture di riferimento di VUS-PR (F10 passo 1, D-34; nota del 2026-12-02 su D-34).

Calcola VUS-PR con l'implementazione ufficiale di TSB-AD (commit fissato) su serie **solo sintetiche** e salva un JSON
con ingressi, valori e provenance, da usare come oracolo nei test della nostra implementazione in numpy.

Si esegue **solo** con l'interprete dell'ambiente separato, in modalità isolata, dalla radice del repository
(PowerShell, un'unica riga):

    & C:\\Users\\predi\\venvs\\vus_ref\\Scripts\\python.exe -I scripts\\vus_reference\\make_vus_fixtures.py
      --metrics-file C:\\Users\\predi\\ref_src\\TSB-AD\\TSB_AD\\evaluation\\basic_metrics.py
      --lock-file C:\\Users\\predi\\venvs\\vus_ref\\lock.txt --out tests\\fixtures\\vus_pr_reference.json

Regole:
  * non importa nulla del progetto; legge solo i due file di TSB-AD indicati e scrive solo ``--out`` (rifiutato se
    esiste già); nessuna chiamata di rete; nessun dato di SMD;
  * prima di eseguire ``basic_metrics.py`` ne verifica lo sha256 (e quello di ``metrics.py``, che non si esegue: si
    controlla solo che ``get_metrics`` chiami ``generate_curve`` come qui, con i default L = 100, 250, 'opt');
  * parametri fissati (D-34): ``slidingWindow`` = L = 100, ``thre`` = 250, ``version`` = 'opt'; si registra anche
    'opt_mem' come riscontro;
  * per ogni caso si salvano anche le AP per buffer (AP_w, w = 0…L), ricavate dalle curve restituite da
    ``RangeAUC_volume_opt`` con la stessa formula del codice ufficiale, per diagnosticare eventuali differenze;
  * gli score si salvano in float64 esatti (``repr`` di ``json``, che si rilegge identico): nessun arrotondamento,
    quindi nessun pari merito artificiale;
  * controllo di scala: gli score di ``multi_events`` moltiplicati per 1e-8 e per 1e8 (casi ``scale_invariance_*``);
    con soglie a ranghi il valore ufficiale dovrebbe essere identico. L'esito si registra in ``scale_check``, senza
    correggere nulla;
  * tempo a muro della versione 'opt' (e 'opt_mem') per ogni caso; sulle due serie da 28.000 punti
    (``realistic_28k``, ``heavy_28k``) ``--repeats`` ripetizioni.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

FIXTURE_FORMAT = 1
SEED = 20261202                     # generatore unico, casi in ordine fisso
SLIDING_WINDOW = 100                # L (D-34)
THRE = 250                          # numero di soglie (D-34)
VERSION = "opt"                     # implementazione predefinita (D-34)
TIMED_CASES = ("realistic_28k", "heavy_28k")                 # casi con --repeats ripetizioni di 'opt'
SCALE_BASE, SCALE_FACTORS = "multi_events", (1e-8, 1e8)      # controllo di scala

REF_URL = "https://github.com/TheDatumOrg/TSB-AD"
REF_COMMIT = "303dffbfc11612995b17b06633f8c9d0ea0e38e5"
REF_SHA256 = {
    "basic_metrics.py": "6996e2eaa4cfe585f97217d9748f386a92deade54db10d9945da35d3dba140e4",
    "metrics.py": "4483a3ee7151ea1efcf2a747c9d9f0a64b4c3e0e4ddaa70e612fe90d7cea4c06",
}
# righe di metrics.py che fissano i default e la chiamata (controllate per testo, il file non si esegue)
METRICS_SIGNATURE = "def get_metrics(score, labels, slidingWindow=100, pred=None, version='opt', thre=250):"
METRICS_CALL = "generate_curve(labels.astype(int), score, slidingWindow, version, thre)"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class FixtureError(RuntimeError):
    """Ingressi o riferimento non validi: lo script si ferma senza scrivere nulla."""


# ---------------------------------------------------------------- riferimento
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise FixtureError(f"commit del riferimento non leggibile in {repo}: {out.stderr.strip()}")
    return out.stdout.strip()


def load_reference(basic_metrics: Path):
    """Verifica sha256 e commit, poi carica ``basic_metrics.py`` per percorso (gli ``__init__`` del pacchetto non si
    eseguono)."""
    basic_metrics = basic_metrics.resolve()
    metrics_py = basic_metrics.with_name("metrics.py")
    repo = basic_metrics.parents[2]
    for p in (basic_metrics, metrics_py):
        if not p.is_file():
            raise FixtureError(f"file del riferimento mancante: {p}")
        got = _sha256(p)
        if got != REF_SHA256[p.name]:
            raise FixtureError(f"{p.name}: sha256 {got} diverso da quello fissato {REF_SHA256[p.name]}")
    commit = _git_commit(repo)
    if commit != REF_COMMIT:
        raise FixtureError(f"commit del riferimento {commit} diverso da quello fissato {REF_COMMIT}")
    text = metrics_py.read_text(encoding="utf-8")
    for needle in (METRICS_SIGNATURE, METRICS_CALL):
        if needle not in text:
            raise FixtureError(f"metrics.py non contiene {needle!r}: chiamata o default diversi da quelli fissati")
    spec = importlib.util.spec_from_file_location("tsb_ad_basic_metrics", basic_metrics)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, {"url": REF_URL, "commit": commit, "files": {
        "TSB_AD/evaluation/basic_metrics.py": REF_SHA256["basic_metrics.py"],
        "TSB_AD/evaluation/metrics.py": REF_SHA256["metrics.py"]},
        "call": "generate_curve(labels.astype(int), score, slidingWindow, version, thre) "
                "(= TSB_AD/evaluation/metrics.py:15)"}


# ---------------------------------------------------------------- serie sintetiche
def labels_from_events(n: int, events: List[Tuple[int, int]]) -> np.ndarray:
    """Etichette 0/1 da eventi [start, end] inclusivi, non sovrapposti e dentro [0, n)."""
    y = np.zeros(n, dtype=np.int64)
    last = -2
    for s, e in sorted(events):
        if not (0 <= s <= e < n) or s <= last + 1:
            raise FixtureError(f"evento non valido o adiacente al precedente: {(s, e)} (n = {n})")
        y[s:e + 1] = 1
        last = e
    return y


def events_of(y: np.ndarray) -> List[List[int]]:
    """Eventi [start, end] inclusivi (forma salvata nel JSON)."""
    d = np.diff(np.concatenate(([0], y, [0])))
    return [[int(s), int(e) - 1] for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def bump_scores(rng, y: np.ndarray, strength: float, noise: float = 1.0, ar: float = 0.0,
                false_bumps: int = 0, miss_prob: float = 0.0) -> np.ndarray:
    """Rumore (AR(1) se ``ar`` > 0) più un aumento dentro gli eventi (ampiezza casuale, eventi mancati con
    probabilità ``miss_prob``) e ``false_bumps`` falsi allarmi fuori dagli eventi."""
    n = len(y)
    eps = rng.normal(0.0, noise, n)
    if ar > 0:
        x = np.empty(n)
        x[0] = eps[0]
        for t in range(1, n):
            x[t] = ar * x[t - 1] + eps[t]
        eps = x
    s = eps.copy()
    for a, b in events_of(y):
        if rng.random() < miss_prob:
            continue
        s[a:b + 1] += strength * rng.uniform(0.5, 1.5)
    normal = np.flatnonzero(y == 0)
    for c in rng.choice(normal, size=false_bumps, replace=False) if false_bumps else []:
        w = int(rng.integers(3, 30))
        lo, hi = max(c - w // 2, 0), min(c + w // 2 + 1, n)
        s[lo:hi] += strength * rng.uniform(0.3, 1.0) * (y[lo:hi] == 0)
    return s


def place_events(rng, n: int, n_events: int, min_len: int, max_len: int, margin: int = 5) -> List[Tuple[int, int]]:
    """Eventi con lunghezza log-uniforme in [min_len, max_len], posizioni casuali non sovrapposte (distanza ≥ margin)."""
    events: List[Tuple[int, int]] = []
    tries = 0
    while len(events) < n_events:
        tries += 1
        if tries > 100_000:
            raise FixtureError("posizionamento degli eventi non riuscito")
        length = int(round(np.exp(rng.uniform(np.log(min_len), np.log(max_len)))))
        s = int(rng.integers(0, n - length))
        e = s + length - 1
        if all(e + margin < a or s > b + margin for a, b in events):
            events.append((s, e))
    return sorted(events)


def build_cases(rng) -> List[Dict[str, Any]]:
    """Casi in ordine fisso; ogni caso: nome, descrizione, etichette, score (prima dell'arrotondamento)."""
    cases: List[Dict[str, Any]] = []

    def add(name: str, description: str, y: np.ndarray, s: np.ndarray) -> None:
        cases.append({"name": name, "description": description, "labels": y, "score": s})

    n = 4000
    y = labels_from_events(n, [(300, 304), (900, 919), (1800, 1859), (2800, 2949)])
    s_me = bump_scores(rng, y, 2.0, false_bumps=5)
    add(SCALE_BASE, "4 eventi di lunghezza 5, 20, 60, 150", y, s_me)
    for f in SCALE_FACTORS:                      # nessun consumo del generatore
        add(f"scale_invariance_{f:g}", f"score di {SCALE_BASE} moltiplicati per {f:g} (controllo di scala)",
            y.copy(), s_me * f)

    n = 3000
    y = labels_from_events(n, [(0, 39), (1500, 1529)])
    add("event_at_start", "un evento che inizia nel primo punto della regione", y, bump_scores(rng, y, 2.0))

    y = labels_from_events(n, [(1200, 1229), (2960, 2999)])
    add("event_at_end", "un evento che finisce nell'ultimo punto della regione", y, bump_scores(rng, y, 2.0))

    n_full, lo, hi = 5000, 1250, 4250
    y_full = labels_from_events(n_full, [(1180, 1299), (2500, 2559), (4200, 4299)])
    s_full = bump_scores(rng, y_full, 2.0, false_bumps=4)
    add("cut_by_region",
        f"serie di {n_full} punti tagliata a [{lo}, {hi}): il primo evento (1180-1299) e l'ultimo (4200-4299) sono "
        "tagliati dai bordi della regione valutata", y_full[lo:hi].copy(), s_full[lo:hi].copy())

    n = 3000
    y = labels_from_events(n, [(1000, 1019), (1050, 1069), (1700, 1719), (1840, 1859)])
    add("close_events", "coppie di eventi a distanza 30 (buffer sovrapposti per w ≥ 32) e 120 (mai uniti con L = 100)",
        y, bump_scores(rng, y, 2.0))

    y = labels_from_events(n, [(400, 400), (1200, 1200), (2100, 2100), (2600, 2601)])
    add("single_point_events", "eventi di un punto (e uno di due)", y, bump_scores(rng, y, 2.5))

    y = labels_from_events(n, [(1400, 1479)])
    add("single_event", "un solo evento", y, bump_scores(rng, y, 1.5, false_bumps=3))

    n = 5000
    y = labels_from_events(n, [(1300, 1324), (3800, 3824)])
    add("low_prevalence", "prevalenza 1% (2 eventi da 25 punti su 5000)", y, bump_scores(rng, y, 1.5, false_bumps=8))

    n = 3000
    y = labels_from_events(n, [(100, 279), (700, 879), (1300, 1479), (1900, 2079), (2500, 2679)])
    add("high_prevalence", "prevalenza 30% (5 eventi da 180 punti su 3000)", y, bump_scores(rng, y, 1.0))

    y = labels_from_events(n, [(500, 539), (1500, 1599), (2400, 2419)])
    raw = bump_scores(rng, y, 1.5)
    add("ties", "score quantizzati su 5 livelli interi (molti pari merito)", y,
        np.clip(np.floor(raw + 2.0), 0, 4).astype(float))

    y = labels_from_events(n, [(800, 849), (2000, 2029)])
    add("constant_score", "score costante (ogni soglia predice tutti i punti)", y, np.full(n, 0.5))

    y = labels_from_events(n, [(600, 659), (1600, 1699), (2500, 2539)])
    add("inverted_detector", "score più basso dentro gli eventi (incrementi di TPR anche negativi)", y,
        -bump_scores(rng, y, 1.5))

    n = 180
    y = labels_from_events(n, [(60, 74), (130, 139)])
    add("short_series", "180 punti, meno delle 250 soglie: indici di soglia ripetuti", y, bump_scores(rng, y, 2.0))

    n = 28_000
    ev = place_events(rng, n, n_events=25, min_len=3, max_len=600)
    y = labels_from_events(n, ev)
    add("realistic_28k",
        "28.000 punti, 25 eventi di lunghezza log-uniforme in [3, 600], rumore AR(1) (0,8), 20% degli eventi "
        "mancati, 40 falsi allarmi; numero di eventi e prevalenza scelti come ipotesi plausibili per una regione di "
        "test di SMD, senza leggere label del dataset", y,
        bump_scores(rng, y, 2.5, ar=0.8, false_bumps=40, miss_prob=0.2))

    ev = place_events(rng, n, n_events=100, min_len=3, max_len=200)
    y = labels_from_events(n, ev)
    add("heavy_28k",
        "28.000 punti, 100 eventi di lunghezza log-uniforme in [3, 200], rumore AR(1) (0,8), 20% degli eventi mancati, "
        "60 falsi allarmi: caso pesante per il costo (passo 1b)", y,
        bump_scores(rng, y, 2.5, ar=0.8, false_bumps=60, miss_prob=0.2))
    return cases


# ---------------------------------------------------------------- calcolo
def ap_per_window(tpr_3d: np.ndarray, prec_3d: np.ndarray) -> List[float]:
    """AP_w con la formula di ``RangeAUC_volume_opt`` (righe 667-671): Σ (TPR_j − TPR_{j−1}) · Prec_j. Si ricostruisce
    la stessa disposizione in memoria del codice ufficiale (colonna 0 di una matrice (thre + 2) × 2, vista strided),
    perché ``np.dot`` su viste contigue o strided può sommare in ordine diverso (ultime cifre)."""
    out = []
    for w in range(tpr_3d.shape[0]):
        tf = np.zeros((tpr_3d.shape[1], 2))
        tf[:, 0] = tpr_3d[w]
        width = tf[1:-1, 0] - tf[:-2, 0]
        out.append(float(np.dot(width, prec_3d[w, 1:])))
    return out


def run_case(ref, case: Dict[str, Any], repeats: int) -> Dict[str, Any]:
    y = case["labels"].astype(int)
    s = np.asarray(case["score"], dtype=np.float64)
    if not np.isfinite(s).all():
        raise FixtureError(f"{case['name']}: score non finiti")
    if y.min() == y.max():
        raise FixtureError(f"{case['name']}: servono punti positivi e negativi")
    timings = {}
    values = {}
    for version in ("opt", "opt_mem"):
        reps = repeats if version == VERSION else 1
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            res = ref.generate_curve(y, s, SLIDING_WINDOW, version, THRE)
            times.append(time.perf_counter() - t0)
        values[version] = float(res[7])
        timings[version] = times
    m = ref.basic_metricor()
    tpr_3d, _, prec_3d, window_3d, _, avg_ap = m.RangeAUC_volume_opt(labels_original=y, score=s,
                                                                    windowSize=SLIDING_WINDOW, thre=THRE)
    ap_w = ap_per_window(np.asarray(tpr_3d), np.asarray(prec_3d))
    if float(avg_ap) != values["opt"]:
        raise FixtureError(f"{case['name']}: valore diretto {avg_ap!r} diverso da generate_curve {values['opt']!r}")
    if len(ap_w) != SLIDING_WINDOW + 1 or list(window_3d) != list(range(SLIDING_WINDOW + 1)):
        raise FixtureError(f"{case['name']}: finestre inattese")
    ap_mean = sum(ap_w) / len(ap_w)                     # stessa somma sequenziale del codice ufficiale (riga 673)
    ap_check = {"identical": ap_mean == values["opt"], "difference": ap_mean - values["opt"]}   # diagnostica
    return {
        "name": case["name"], "description": case["description"], "n": int(len(y)),
        "events": events_of(y), "n_events": len(events_of(y)), "prevalence": float(y.mean()),
        "score": [float(v) for v in s],
        "vus_pr": values["opt"], "vus_pr_opt_mem": values["opt_mem"],
        "opt_mem_identical": values["opt"] == values["opt_mem"],
        "ap_per_window": ap_w, "ap_per_window_mean_check": ap_check,
        "seconds": {"opt": timings["opt"], "opt_mem": timings["opt_mem"]},
    }


def environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python": sys.version.split()[0], "implementation": platform.python_implementation(),
        "platform": platform.platform(), "numpy": np.__version__,
        "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}, "cpu_count": os.cpu_count(),
    }
    try:
        import sklearn
        env["scikit_learn"] = sklearn.__version__
    except ImportError:
        env["scikit_learn"] = None
    try:
        from threadpoolctl import threadpool_info
        env["threadpools"] = [{k: d.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
                              for d in threadpool_info()]
    except ImportError:
        env["threadpools"] = None
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics-file", required=True, type=Path, help="TSB_AD/evaluation/basic_metrics.py")
    ap.add_argument("--out", required=True, type=Path, help="JSON delle fixture (non deve esistere)")
    ap.add_argument("--repeats", type=int, default=3, help="ripetizioni di 'opt' per il cronometro (default 3)")
    ap.add_argument("--lock-file", type=Path, default=None, help="pip freeze dell'ambiente separato (facoltativo)")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FixtureError(f"{args.out} esiste già: rifiutato (nessuna sovrascrittura)")
    if args.repeats < 1:
        raise FixtureError("--repeats deve essere ≥ 1")
    ref, provenance = load_reference(args.metrics_file)
    rng = np.random.default_rng(SEED)
    cases = build_cases(rng)
    results = []
    for c in cases:
        reps = args.repeats if c["name"] in TIMED_CASES else 1
        print(f"{c['name']}: n = {len(c['labels'])}", file=sys.stderr, flush=True)
        r = run_case(ref, c, reps)
        print(f"  VUS-PR = {r['vus_pr']!r}  opt {min(r['seconds']['opt']):.2f} s", file=sys.stderr, flush=True)
        results.append(r)
    by_name = {r["name"]: r for r in results}
    base = by_name[SCALE_BASE]["vus_pr"]
    scale_check = {"base_case": SCALE_BASE, "base_vus_pr": base, "factors": {}}
    for f in SCALE_FACTORS:
        v = by_name[f"scale_invariance_{f:g}"]["vus_pr"]
        scale_check["factors"][f"{f:g}"] = {"vus_pr": v, "identical": v == base, "difference": v - base}
    lock = None
    if args.lock_file is not None:
        lock = [ln.strip() for ln in args.lock_file.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    doc = {
        "fixture_format": FIXTURE_FORMAT,
        "metric": "VUS-PR",
        "parameters": {"slidingWindow": SLIDING_WINDOW, "thre": THRE, "version": VERSION},
        "score_dtype": "float64 (repr esatto, nessun arrotondamento)",
        "scale_check": scale_check,
        "reference": provenance,
        "generator": {"script": "scripts/vus_reference/make_vus_fixtures.py", "seed": SEED,
                      "rng": "numpy.random.default_rng(seed), casi in ordine fisso"},
        "environment": dict(environment(), lock=lock),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        fh.write("\n")
    os.replace(tmp, args.out)
    print(f"scritto {args.out} ({len(results)} casi)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FixtureError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        sys.exit(2)
