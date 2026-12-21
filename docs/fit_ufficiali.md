# Fit dei run ufficiali: componenti della PCA, epoche e finestre

Riepilogo descrittivo dei fit di F11, separato per i due esperimenti: `official` (τ = 0,02, primario) e
`official_tau0` (τ = 0). τ è `min_range`. Nessuna metrica di prestazione è letta o riportata.

## 1. Fonte e metodo

- **Data:** 2026-12-21.
- **Fonte:** tabella `fits` (`tables/fits.csv.gz`) delle due analisi, in sola lettura; 638 fit per esperimento, tutti
  `complete`, sulle 22 macchine di valutazione.

| esperimento | cartella in `store_official/runs/official/` | run di fit | run di analisi | sha256 di `fits.csv.gz` |
|---|---|---|---|---|
| `official` | `official/analyses/4f0321e440bf` | `20261213T162305-42de70f8` | `20261214T002138-a688c39d` | `ab7993de6447fe502c4818d08761d0d2060bc0b3483f7f400ec16548cce4d4ee` |
| `official_tau0` | `official_tau0/analyses/e08935dfa84a` | `20261214T021342-571c7ea0` | `20261214T101319-2999b3c7` | `f8faf1917b8e60a244575a09685a24b674fec4bb20d341338533c724ddf74f62` |

- **Commit dei run:** `7395cf8a0e2e044c1b6ad5c8a1c802d3efadb1aa`, `dirty` falso, per i quattro run
  (`store_official/registry.csv`).
- **Comando**, dalla radice del repository: `& $py <file.py>`, con `$py` l'interprete di riferimento (D-55) e
  `<file.py>` lo script del §4, salvato fuori dal repository. Lo script stampa i §2 e §3 per intero.
- **Modelli:** `n_components` configurato è una quota di varianza (0,99 per `pca`, 0,6 per `pca_pointwise`); qui si
  riporta il numero di componenti risultante. Le due PCA sono deterministiche: un fit per macchina. I tre modelli
  addestrati hanno 22 macchine × 5 seed (42–46) = 110 fit ciascuno.
- **Fit al tetto (D-39):** `stopped_epoch` = 100 e `stopped_epoch` − `best_epoch` < 10. Un fit fermo all'epoca 100
  con differenza 10 è un early stopping e si conta a parte; così anche i `best_epoch` nulli.
- **Mediane:** su 22 macchine per le PCA, su 110 fit per i modelli addestrati.

## 2. `official` (analisi `4f0321e440bf`)

### 2.1 Componenti della PCA

| macchina | `pca` | `pca_pointwise` |
|---|---|---|
| machine-1-2 | 934 | 7 |
| machine-1-3 | 264 | 2 |
| machine-1-4 | 284 | 2 |
| machine-1-5 | 482 | 3 |
| machine-1-6 | 471 | 3 |
| machine-1-8 | 466 | 2 |
| machine-2-1 | 616 | 4 |
| machine-2-2 | 612 | 4 |
| machine-2-3 | 595 | 3 |
| machine-2-4 | 555 | 3 |
| machine-2-5 | 338 | 4 |
| machine-2-7 | 411 | 3 |
| machine-2-9 | 372 | 4 |
| machine-3-1 | 256 | 2 |
| machine-3-2 | 498 | 5 |
| machine-3-3 | 402 | 3 |
| machine-3-4 | 853 | 3 |
| machine-3-5 | 700 | 4 |
| machine-3-6 | 336 | 1 |
| machine-3-7 | 163 | 3 |
| machine-3-9 | 241 | 2 |
| machine-3-10 | 215 | 3 |

| modello | minimo | mediana | massimo |
|---|---|---|---|
| `pca` | 163 | 438,5 | 934 |
| `pca_pointwise` | 1 | 3 | 7 |

### 2.2 Epoche dei modelli addestrati

| modello | fit | al tetto (D-39) | early stopping all'epoca 100 | `best_epoch` nulli |
|---|---|---|---|---|
| `conv_autoencoder` | 110 | 19 | 3 | 0 |
| `lstm_autoencoder` | 110 | 1 | 1 | 0 |
| `lstm_forecaster` | 110 | 6 | 0 | 0 |

| modello | `best_epoch` min | mediana | max | `stopped_epoch` min | mediana | max |
|---|---|---|---|---|---|---|
| `conv_autoencoder` | 20 | 67,5 | 100 | 30 | 77,5 | 100 |
| `lstm_autoencoder` | 3 | 46 | 99 | 13 | 56 | 100 |
| `lstm_forecaster` | 3 | 51 | 100 | 13 | 61 | 100 |

Fit al tetto (`stopped_epoch` = 100 in tutti):

| modello | macchina | seed | `best_epoch` |
|---|---|---|---|
| `conv_autoencoder` | machine-1-2 | 43 | 100 |
| `conv_autoencoder` | machine-1-2 | 46 | 98 |
| `conv_autoencoder` | machine-1-5 | 45 | 94 |
| `conv_autoencoder` | machine-1-6 | 42 | 98 |
| `conv_autoencoder` | machine-2-1 | 42 | 99 |
| `conv_autoencoder` | machine-2-2 | 44 | 92 |
| `conv_autoencoder` | machine-2-2 | 46 | 98 |
| `conv_autoencoder` | machine-2-4 | 42 | 100 |
| `conv_autoencoder` | machine-2-4 | 44 | 95 |
| `conv_autoencoder` | machine-2-4 | 46 | 97 |
| `conv_autoencoder` | machine-3-1 | 43 | 100 |
| `conv_autoencoder` | machine-3-1 | 46 | 93 |
| `conv_autoencoder` | machine-3-3 | 42 | 98 |
| `conv_autoencoder` | machine-3-5 | 43 | 100 |
| `conv_autoencoder` | machine-3-5 | 44 | 99 |
| `conv_autoencoder` | machine-3-5 | 45 | 95 |
| `conv_autoencoder` | machine-3-5 | 46 | 98 |
| `conv_autoencoder` | machine-3-7 | 43 | 95 |
| `conv_autoencoder` | machine-3-9 | 44 | 93 |
| `lstm_autoencoder` | machine-1-5 | 46 | 99 |
| `lstm_forecaster` | machine-1-2 | 43 | 96 |
| `lstm_forecaster` | machine-2-5 | 44 | 99 |
| `lstm_forecaster` | machine-3-5 | 42 | 99 |
| `lstm_forecaster` | machine-3-5 | 44 | 96 |
| `lstm_forecaster` | machine-3-5 | 46 | 100 |
| `lstm_forecaster` | machine-3-6 | 42 | 97 |

### 2.3 Finestre di fit della PCA a finestre

`n_fit_windows` di `pca` sulle 22 macchine: minimo 2823, massimo 3428.

## 3. `official_tau0` (analisi `e08935dfa84a`)

### 3.1 Componenti della PCA

| macchina | `pca` | `pca_pointwise` |
|---|---|---|
| machine-1-2 | 934 | 7 |
| machine-1-3 | 268 | 2 |
| machine-1-4 | 268 | 2 |
| machine-1-5 | 495 | 3 |
| machine-1-6 | 471 | 3 |
| machine-1-8 | 466 | 2 |
| machine-2-1 | 616 | 4 |
| machine-2-2 | 614 | 4 |
| machine-2-3 | 598 | 3 |
| machine-2-4 | 555 | 3 |
| machine-2-5 | 338 | 4 |
| machine-2-7 | 411 | 3 |
| machine-2-9 | 371 | 4 |
| machine-3-1 | 275 | 2 |
| machine-3-2 | 498 | 5 |
| machine-3-3 | 402 | 3 |
| machine-3-4 | 855 | 3 |
| machine-3-5 | 697 | 4 |
| machine-3-6 | 336 | 1 |
| machine-3-7 | 171 | 3 |
| machine-3-9 | 249 | 2 |
| machine-3-10 | 215 | 3 |

| modello | minimo | mediana | massimo |
|---|---|---|---|
| `pca` | 171 | 438,5 | 934 |
| `pca_pointwise` | 1 | 3 | 7 |

### 3.2 Epoche dei modelli addestrati

| modello | fit | al tetto (D-39) | early stopping all'epoca 100 | `best_epoch` nulli |
|---|---|---|---|---|
| `conv_autoencoder` | 110 | 22 | 3 | 0 |
| `lstm_autoencoder` | 110 | 2 | 0 | 0 |
| `lstm_forecaster` | 110 | 7 | 0 | 0 |

| modello | `best_epoch` min | mediana | max | `stopped_epoch` min | mediana | max |
|---|---|---|---|---|---|---|
| `conv_autoencoder` | 20 | 65 | 100 | 30 | 75 | 100 |
| `lstm_autoencoder` | 4 | 45 | 96 | 14 | 55 | 100 |
| `lstm_forecaster` | 3 | 52 | 99 | 13 | 62 | 100 |

Fit al tetto (`stopped_epoch` = 100 in tutti):

| modello | macchina | seed | `best_epoch` |
|---|---|---|---|
| `conv_autoencoder` | machine-1-2 | 43 | 100 |
| `conv_autoencoder` | machine-1-2 | 46 | 98 |
| `conv_autoencoder` | machine-1-5 | 44 | 100 |
| `conv_autoencoder` | machine-1-5 | 46 | 100 |
| `conv_autoencoder` | machine-1-6 | 42 | 98 |
| `conv_autoencoder` | machine-2-1 | 42 | 99 |
| `conv_autoencoder` | machine-2-4 | 42 | 100 |
| `conv_autoencoder` | machine-2-4 | 44 | 95 |
| `conv_autoencoder` | machine-2-4 | 46 | 97 |
| `conv_autoencoder` | machine-2-9 | 44 | 98 |
| `conv_autoencoder` | machine-3-1 | 43 | 99 |
| `conv_autoencoder` | machine-3-1 | 44 | 96 |
| `conv_autoencoder` | machine-3-1 | 46 | 100 |
| `conv_autoencoder` | machine-3-3 | 42 | 98 |
| `conv_autoencoder` | machine-3-4 | 42 | 95 |
| `conv_autoencoder` | machine-3-4 | 46 | 99 |
| `conv_autoencoder` | machine-3-5 | 42 | 97 |
| `conv_autoencoder` | machine-3-5 | 43 | 100 |
| `conv_autoencoder` | machine-3-5 | 44 | 99 |
| `conv_autoencoder` | machine-3-5 | 45 | 91 |
| `conv_autoencoder` | machine-3-7 | 43 | 95 |
| `conv_autoencoder` | machine-3-7 | 44 | 96 |
| `lstm_autoencoder` | machine-1-5 | 43 | 95 |
| `lstm_autoencoder` | machine-2-2 | 43 | 96 |
| `lstm_forecaster` | machine-1-2 | 43 | 96 |
| `lstm_forecaster` | machine-2-5 | 44 | 99 |
| `lstm_forecaster` | machine-2-9 | 44 | 93 |
| `lstm_forecaster` | machine-3-5 | 42 | 99 |
| `lstm_forecaster` | machine-3-5 | 43 | 92 |
| `lstm_forecaster` | machine-3-5 | 44 | 95 |
| `lstm_forecaster` | machine-3-6 | 42 | 97 |

### 3.3 Finestre di fit della PCA a finestre

`n_fit_windows` di `pca` sulle 22 macchine: minimo 2823, massimo 3428.

## 4. Script

```python
"""Sola lettura: tabelle di docs/fit_ufficiali.md dalle tabelle `fits` ufficiali (nessuna metrica)."""
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
MAX_EPOCHS, PATIENCE = 100, 10  # D-39
RUNS = (("official", "4f0321e440bf"), ("official_tau0", "e08935dfa84a"))
COLS = ["machine", "model", "seed", "status", "best_epoch", "stopped_epoch", "n_components", "n_fit_windows"]
TRAINED = ("conv_autoencoder", "lstm_autoencoder", "lstm_forecaster")


def num(x):
    return f"{x:.1f}".rstrip("0").rstrip(".").replace(".", ",")


def mmm(s):
    return f"{num(s.min())} | {num(s.median())} | {num(s.max())}"


def key(machine):
    return [int(p) for p in machine.split("-")[1:]]


for i, (exp, aid) in enumerate(RUNS, start=2):
    d = pd.read_csv(f"store_official/runs/official/{exp}/analyses/{aid}/tables/fits.csv.gz", usecols=COLS)
    assert (d.status == "complete").all() and d.machine.nunique() == 22
    print(f"## {i}. `{exp}` (analisi `{aid}`)\n\n### {i}.1 Componenti della PCA\n")
    pca = {m: d[d.model == m].set_index("machine") for m in ("pca", "pca_pointwise")}
    assert all(len(g) == 22 and g.index.is_unique and g.n_components.notna().all() for g in pca.values())
    print("| macchina | `pca` | `pca_pointwise` |\n|---|---|---|")
    for m in sorted(pca["pca"].index, key=key):
        print(f"| {m} | " + " | ".join(num(g.n_components[m]) for g in pca.values()) + " |")
    print("\n| modello | minimo | mediana | massimo |\n|---|---|---|---|")
    for name, g in pca.items():
        print(f"| `{name}` | {mmm(g.n_components)} |")
    print(f"\n### {i}.2 Epoche dei modelli addestrati\n")
    print("| modello | fit | al tetto (D-39) | early stopping all'epoca 100 | `best_epoch` nulli |\n|---|---|---|---|---|")
    caps = {}
    for name in TRAINED:
        g = d[d.model == name]
        assert len(g) == 110 and g.stopped_epoch.notna().all()
        at_max, gap = g.stopped_epoch == MAX_EPOCHS, g.stopped_epoch - g.best_epoch
        caps[name] = g[at_max & (gap < PATIENCE)]
        print(f"| `{name}` | {len(g)} | {len(caps[name])} | {(at_max & (gap >= PATIENCE)).sum()} | {g.best_epoch.isna().sum()} |")
    print("\n| modello | `best_epoch` min | mediana | max | `stopped_epoch` min | mediana | max |\n|---|---|---|---|---|---|---|")
    for name in TRAINED:
        g = d[d.model == name]
        print(f"| `{name}` | {mmm(g.best_epoch)} | {mmm(g.stopped_epoch)} |")
    print("\nFit al tetto (`stopped_epoch` = 100 in tutti):\n\n| modello | macchina | seed | `best_epoch` |\n|---|---|---|---|")
    for name, g in caps.items():
        for r in sorted(g.itertuples(), key=lambda r: (key(r.machine), r.seed)):
            print(f"| `{name}` | {r.machine} | {r.seed} | {num(r.best_epoch)} |")
    w = pca["pca"].n_fit_windows
    print(f"\n### {i}.3 Finestre di fit della PCA a finestre\n\n`n_fit_windows` di `pca` sulle 22 macchine: minimo {w.min()}, massimo {w.max()}.\n")
```
