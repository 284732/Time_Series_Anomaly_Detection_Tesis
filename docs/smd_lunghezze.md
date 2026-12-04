# Lunghezze di train e test delle 28 macchine di SMD

Controllo descrittivo per il capitolo 3 della tesi: verifica dei totali dichiarati nel README di OmniAnomaly e
variabilità delle lunghezze tra macchine.

- **Data:** 2026-12-04.
- **Commit di partenza:** `247973f` (albero pulito); script e test aggiunti come file nuovi, non ancora versionati al
  momento del run (in `summary.json` risulta quindi `dirty: true`).
- **Script:** `scripts/smd_lengths.py` (test: `tests/test_smd_lengths.py`, dati sintetici).
- **Comando:** `& $py scripts/smd_lengths.py --out <cartella_nuova>` dalla radice del repository; il run di questo
  documento ha scritto in `reports_local/smd_lengths/` (`lengths.csv`, `summary.json`, `report.md`; cartella esclusa da
  git).
- **Ingressi:** spec `configs/datasets/smd.yaml` (D-58), ruoli da `configs/dev_machines.yaml` (D-51), cartella dei
  dati `data.data_dir` di `configs/base.yaml` (`dataset/`).

## 1. Confronto con il README di OmniAnomaly

| parte | somma sulle 28 macchine | README | uguale | differenza |
|---|---|---|---|---|
| train | 708.405 | 708.405 | sì | 0 |
| test | 708.420 | 708.420 | sì | 0 |

I valori del README sono quindi **totali sulle 28 macchine**, non valori per macchina. Una macchina ha in media
25.300,2 istanti nel train e 25.300,7 nel test (708.405 / 28 e 708.420 / 28).

## 2. Tabella per macchina

| macchina | gruppo | ruolo | righe train | righe test | test − train |
|---|---|---|---|---|---|
| machine-1-1 | 1 | dev | 28.479 | 28.479 | 0 |
| machine-1-2 | 1 | eval | 23.694 | 23.694 | 0 |
| machine-1-3 | 1 | eval | 23.702 | 23.703 | +1 |
| machine-1-4 | 1 | eval | 23.706 | 23.707 | +1 |
| machine-1-5 | 1 | eval | 23.705 | 23.706 | +1 |
| machine-1-6 | 1 | eval | 23.688 | 23.689 | +1 |
| machine-1-7 | 1 | dev | 23.697 | 23.697 | 0 |
| machine-1-8 | 1 | eval | 23.698 | 23.699 | +1 |
| machine-2-1 | 2 | eval | 23.693 | 23.694 | +1 |
| machine-2-2 | 2 | eval | 23.699 | 23.700 | +1 |
| machine-2-3 | 2 | eval | 23.688 | 23.689 | +1 |
| machine-2-4 | 2 | eval | 23.689 | 23.689 | 0 |
| machine-2-5 | 2 | eval | 23.688 | 23.689 | +1 |
| machine-2-6 | 2 | dev | 28.743 | 28.743 | 0 |
| machine-2-7 | 2 | eval | 23.696 | 23.696 | 0 |
| machine-2-8 | 2 | dev | 23.702 | 23.703 | +1 |
| machine-2-9 | 2 | eval | 28.722 | 28.722 | 0 |
| machine-3-1 | 3 | eval | 28.700 | 28.700 | 0 |
| machine-3-2 | 3 | eval | 23.702 | 23.703 | +1 |
| machine-3-3 | 3 | eval | 23.703 | 23.703 | 0 |
| machine-3-4 | 3 | eval | 23.687 | 23.687 | 0 |
| machine-3-5 | 3 | eval | 23.690 | 23.691 | +1 |
| machine-3-6 | 3 | eval | 28.726 | 28.726 | 0 |
| machine-3-7 | 3 | eval | 28.705 | 28.705 | 0 |
| machine-3-8 | 3 | dev | 28.703 | 28.704 | +1 |
| machine-3-9 | 3 | eval | 28.713 | 28.713 | 0 |
| machine-3-10 | 3 | eval | 23.692 | 23.693 | +1 |
| machine-3-11 | 3 | dev | 28.695 | 28.696 | +1 |

## 3. Riepiloghi

| parte | minimo | macchina | massimo | macchina | media | mediana |
|---|---|---|---|---|---|---|
| train | 23.687 | machine-3-4 | 28.743 | machine-2-6 | 25.300,2 | 23.702 |
| test | 23.687 | machine-3-4 | 28.743 | machine-2-6 | 25.300,7 | 23.703 |

Minimo e massimo sono realizzati da una sola macchina ciascuno.

**Distribuzione bimodale** (lettura della tabella del §2): 19 macchine hanno 23.687–23.707 righe per parte, 9 ne
hanno 28.479–28.743 (1-1, 2-6, 2-9, 3-1, 3-6, 3-7, 3-8, 3-9, 3-11). Nessuna macchina sta tra i due blocchi. La media
(≈ 25.300) non corrisponde quindi a nessuna macchina reale; la mediana (≈ 23.700) descrive la macchina tipica.

**Per gruppo** (solo descrittivo):

| gruppo | macchine | somma train | somma test |
|---|---|---|---|
| 1 | 8 | 194.369 | 194.374 |
| 2 | 9 | 223.320 | 223.325 |
| 3 | 11 | 290.716 | 290.721 |

## 4. Controlli

- **|test − train| ≤ 1 (D-32, `max_len_diff` di D-58):** superato per tutte le 28 macchine. Differenza 0 in 13
  macchine, +1 in 15; nessuna macchina ha il train più lungo del test.
- **Train più corto = 23.687 righe (D-04, D-38):** confermato, machine-3-4.
- **Coerenza con `docs/f8_protocol_switch.md`:** per le 6 macchine dev, `n_eval_points` dello scenario `primary` più
  2·(W − 1) = 198 coincide con le righe del test contate qui (1-1: 28.281 + 198 = 28.479; 1-7: 23.697; 2-6: 28.743;
  2-8: 23.703; 3-11: 28.696; 3-8: 28.704); i punti con contesto (V1) più 99 danno gli stessi valori.

## 5. Fonte e limiti

- **Solo conteggi di righe.** Lo script conta le righe di `train/<m>.txt` e `test/<m>.txt` con
  `src.planning.cost.count_lines` (stessa lettura del passo 8 di F9). Non carica valori e non controlla il numero di
  colonne: il controllo dei 38 sensori e dei valori resta al manifest (D-58).
- **Nessuna label letta.** I file di `test_label/` e `interpretation_label/` non vengono mai aperti (il test verifica
  che nessun file di label sia aperto). `build_manifest` elenca soltanto i nomi dei file nelle cartelle per
  l'inventario; gli hash non vengono calcolati. La lettura è quindi ammessa anche per le 22 macchine di valutazione.
- **Righe = istanti** sotto l'ipotesi, già dichiarata in D-32, di campionamento regolare senza buchi interni, non
  verificabile sui file distribuiti.
- **README:** i totali 708.405 e 708.420 vengono dal README di OmniAnomaly, che non specifica se siano totali o per
  macchina; questa verifica stabilisce che sono totali.
