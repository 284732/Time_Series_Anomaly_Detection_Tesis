"""
Metriche dello stadio di analisi (F6, D-34, D-72 C2–C4, V10). Funzioni pure su score per timestamp, label e maschera
di valutazione; nessuna soglia viene calcolata qui (``thresholds.py``, passo 4).

Regione valutata: come ``protocol.evaluate_timestamps`` (maschera contigua, almeno un positivo e un negativo) e nessuno
score non finito dentro (passo 6.0: anche ±inf, che lo storico faceva fallire dentro scikit-learn); altrimenti
``ValueError``, che l'analisi registra come riga NaN (C12).

Metriche senza soglia (tabella ``free``): ``ap``, ``roc_auc`` (stesse chiamate di ``evaluate_timestamps``),
``ap_norm`` = (AP − p) / (1 − p), ``ap_over_p`` = AP / p, ``vus_pr`` (sotto); diagnostica ``best_f1_oracle`` = cella B.

VUS-PR (D-34, note del 2026-12-02): definizione di TSB-AD, commit ``303dffb``,
``basic_metricor.RangeAUC_volume_opt`` con ``slidingWindow`` = L = 100, ``thre`` = 250, ``version`` = 'opt', calcolata
sulla regione valutata. 250 soglie ai ranghi ``int(linspace(0, n − 1, 250))`` dello score ordinato in modo
decrescente; allarme se s ≥ τ; per w = 0…L buffer di ⌊w/2⌋ punti per lato con peso √(1 − d/w) (somma, poi minimo con
1); segmenti estesi uniti se si sovrappongono; TPR = min(TP/P_new, 1) · (segmenti toccati / segmenti),
P_new = (P + N_lab)/2, Prec = TP/N_pred; AP_w = Σ_j (TPR_j − TPR_{j−1}) · Prec_j con TPR_0 = 0, senza il punto finale
(1, 1) e senza troncare gli incrementi negativi; VUS-PR = media delle AP_w. Le stranezze della definizione si
dichiarano, non si correggono. Implementazione con le stesse formule e somme in ordine diverso (scarti con le fixture
≤ 4,4e-16, tolleranza dei test 1e-12): TP_j = E_j + B_j e N_lab_j = P + B_j (E_j punti degli eventi predetti, B_j
somma dei pesi dei punti di buffer predetti), con somme cumulative sull'indice della prima soglia che predice ogni
punto; pesi del buffer accumulati nello stesso ordine del codice ufficiale.

Metriche con soglia (tabella ``thr``), allarme se s_t ≥ τ (τ scalare o per punto, politiche mobili):
  * formula unica dell'F1 (C2): conteggi e formula di ``protocol._prf``, 2PR/(P+R); mai ``protocols.py``, la cui formula
    2tp/(2tp+fp+fn) differisce nell'ultimo bit;
  * ``fpr`` = fp / (n · (1 − p)), stessa espressione di ``FPR_at_thr`` in ``main.make_summary_row`` (parità bit a bit
    con il summary legacy);
  * per evento, sugli eventi della regione valutata (un evento tagliato dalla maschera inizia al suo bordo):
    ``event_recall``, ``fa_segments`` (segmenti di allarme che non toccano nessun punto anomalo, come lo storico),
    ``false_alarms_per_1440`` = fa_segments · 1440 / n_eval_points, anomali compresi (C3; mai «al giorno»),
    ``detection_delay`` = media, sui soli eventi rilevati, di (primo allarme nell'evento − inizio), NaN se nessun
    evento è rilevato (C4; da leggere sempre con ``events_detected`` / ``event_recall``; sottostimato nello scenario
    primario per gli eventi tagliati dalla maschera);
  * con point adjustment (``pa``) solo ``f1`` (V10).

Celle 2×2 (C2): C = statica, no PA; D = statica, PA; B = oracolo, no PA = ``best_f1`` di ``evaluate_timestamps``
(stesso codice); A = oracolo, PA = ricerca esatta sui massimi dei segmenti anomali (l'ottimo cade sempre su uno di
essi), ciascuno valutato con ``_prf`` dopo ``point_adjust``.
"""

from typing import Any, Dict, List, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.evaluation.protocol import _prf, _segments, point_adjust
from src.pipeline.table_schema import THR_METRICS, THRESHOLD_POLICIES

POINTS_PER_DAY_LABEL = 1440                     # «ogni 1.440 punti» (C3): un giorno solo a 1 punto al minuto
ORACLE = "oracle"
VUS_SLIDING_WINDOW = 100                        # L di VUS-PR, fissato da D-34 (parte della definizione)
VUS_THRE = 250                                  # numero di soglie di VUS-PR, fissato da D-34


def eval_region(y_true: np.ndarray, scores: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """(y, s, lo, hi) della regione valutata, con gli stessi controlli di ``evaluate_timestamps``."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        raise ValueError("Maschera di valutazione vuota")
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    if not np.asarray(mask)[lo:hi].all():
        raise ValueError("La maschera di valutazione deve essere contigua")
    y, s = y_true[lo:hi], scores[lo:hi]
    if not np.isfinite(s).all():                    # passo 6.0: anche ±inf (prima solo NaN), D-44
        raise ValueError("score non finiti (NaN o inf) dentro la maschera")
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise ValueError("Servono almeno un punto positivo e uno negativo")
    return y, s, lo, hi


def _best_f1(y: np.ndarray, s: np.ndarray) -> float:
    """Cella B: stesse istruzioni di ``evaluate_timestamps`` (``best_f1``)."""
    precision, recall, _ = precision_recall_curve(y, s)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1[int(np.argmax(f1[:-1]))])


def _best_f1_pa(y: np.ndarray, s: np.ndarray) -> float:
    """Cella A: massimo dell'F1 con PA sui massimi dei segmenti anomali (``_prf`` dopo ``point_adjust``)."""
    cands = np.unique([s[a:b].max() for a, b in _segments(y)])
    return max(_prf(y, point_adjust(y, (s >= c).astype(int)))["f1"] for c in cands)


def _vus_first_threshold(neg_tau: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Indice della prima soglia che predice ogni valore (τ non crescente, allarme se s ≥ τ)."""
    return np.searchsorted(neg_tau, -values, side="left")


def _vus_buffer_half(w: int) -> int:
    """Punti di buffer per lato con larghezza w (``sequencing``: ⌊w/2⌋)."""
    return w // 2


def _vus_ap(tpr: np.ndarray, prec: np.ndarray) -> float:
    """AP_w = Σ_j (TPR_j − TPR_{j−1}) · Prec_j con TPR_0 = 0: senza il punto finale, incrementi non troncati."""
    return float(np.dot(np.diff(np.concatenate(([0.0], tpr))), prec))


def vus_pr_curve(y: np.ndarray, s: np.ndarray, sliding_window: int = VUS_SLIDING_WINDOW,
                 thre: int = VUS_THRE) -> Tuple[float, List[float]]:
    """(VUS-PR, AP_w per w = 0…L) di una regione con almeno un evento (definizione nel docstring del modulo)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    n = len(s)
    d = np.diff(np.concatenate(([0], y, [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    if len(starts) == 0:
        raise ValueError("Servono almeno un punto positivo e uno negativo")
    P = np.sum(y)
    neg_tau = np.sort(-s)[np.linspace(0, n - 1, thre).astype(int)]      # −τ_j, non decrescente
    J = _vus_first_threshold(neg_tau, s)
    n_pred = np.cumsum(np.bincount(J, minlength=thre)[:thre]).astype(float)
    is_event = y == 1
    E = np.cumsum(np.bincount(J[is_event], minlength=thre)[:thre]).astype(float)
    s_ext = np.concatenate((s, [-np.inf]))                    # sentinella per reduceat sull'ultimo confine
    acc = np.zeros(n)
    ap: List[float] = []
    for w in range(sliding_window + 1):
        h = _vus_buffer_half(w)
        if h > 0:                                              # pesi del buffer, nell'ordine di ``sequencing``
            dd = np.arange(1, h + 1)
            wt = np.sqrt(1 - dd / w)
            pos = np.concatenate((ends[:, None] + dd[None, :], starts[:, None] - dd[None, ::-1]), axis=1).ravel()
            val = np.broadcast_to(np.concatenate((wt, wt[::-1])), (len(starts), 2 * h)).ravel()
            ok = (pos >= 0) & (pos < n)
            pos, val = pos[ok], val[ok]
            np.add.at(acc, pos, val)
            upos = np.unique(pos)
            lab = np.minimum(1.0, acc[upos])
            acc[upos] = 0.0
            keep = ~is_event[upos]
            B = np.cumsum(np.bincount(J[upos[keep]], weights=lab[keep], minlength=thre)[:thre])
        else:
            B = np.zeros(thre)
        brk = (ends[:-1] + h) < (starts[1:] - h)               # segmenti estesi (``new_sequence``)
        a = np.concatenate(([max(starts[0] - h, 0)], (starts[1:] - h)[brk]))
        b = np.concatenate(((ends[:-1] + h)[brk], [min(ends[-1] + h, n - 1)]))
        bounds = np.empty(2 * len(a), dtype=np.int64)
        bounds[0::2], bounds[1::2] = a, b + 1
        seg_max = np.maximum.reduceat(s_ext, bounds)[0::2]
        existence = np.cumsum(np.bincount(_vus_first_threshold(neg_tau, seg_max), minlength=thre)[:thre])
        TP = E + B
        P_new = (P + (P + B)) / 2
        tpr = np.minimum(TP / P_new, 1) * (existence / len(a))
        ap.append(_vus_ap(tpr, TP / n_pred))
    return sum(ap) / len(ap), ap


def free_metrics(y_true: np.ndarray, scores: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    y, s, _, _ = eval_region(y_true, scores, mask)
    p = int(y.sum()) / len(y)
    ap = float(average_precision_score(y, s))
    return {"ap": ap, "ap_norm": (ap - p) / (1 - p), "roc_auc": float(roc_auc_score(y, s)), "ap_over_p": ap / p,
            "vus_pr": vus_pr_curve(y, s)[0], "best_f1_oracle": _best_f1(y, s),
            "n_eval_points": int(len(y)), "n_events": len(_segments(y)), "prevalence": p}


def _pred(s: np.ndarray, threshold: Union[float, np.ndarray], lo: int, hi: int) -> np.ndarray:
    if np.ndim(threshold) == 0:
        return (s >= float(threshold)).astype(int)
    tau = np.asarray(threshold, dtype=float)[lo:hi]
    if np.isnan(tau).any():
        raise ValueError("NaN nella soglia dentro la maschera (storia di cal insufficiente, D-72 C15)")
    return (s >= tau).astype(int)


def thr_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: Union[float, np.ndarray], mask: np.ndarray,
                pa: bool) -> Dict[str, Any]:
    """Metriche con soglia della regione; con ``pa`` solo ``f1`` (V10). Contiene anche ``n_eval_points``,
    ``n_events``, ``prevalence`` (colonne di misura) e, senza PA, ``events_detected``."""
    y, s, lo, hi = eval_region(y_true, scores, mask)
    pred = _pred(s, threshold, lo, hi)
    n, n_pos = len(y), int(y.sum())
    prevalence = n_pos / n
    true_seg = _segments(y)
    out: Dict[str, Any] = {"n_eval_points": n, "n_events": len(true_seg), "prevalence": prevalence}
    if pa:
        out["f1"] = _prf(y, point_adjust(y, pred))["f1"]
        return out
    prf = _prf(y, pred)
    detected, delays = 0, []
    for a, b in true_seg:
        hits = np.flatnonzero(pred[a:b])
        if hits.size:
            detected += 1
            delays.append(int(hits[0]))
    fa = sum(1 for a, b in _segments(pred) if not y[a:b].any())
    out.update(f1=prf["f1"], precision=prf["precision"], recall=prf["recall"],
               fpr=prf["fp"] / (n * (1 - prevalence)),
               events_detected=detected, event_recall=detected / len(true_seg),
               detection_delay=float(np.mean(delays)) if delays else float("nan"),
               fa_segments=fa, false_alarms_per_1440=fa * POINTS_PER_DAY_LABEL / n)
    return out


def oracle_f1(y_true: np.ndarray, scores: np.ndarray, mask: np.ndarray, pa: bool) -> float:
    """F1 oracolo (limite superiore diagnostico, usa le label del test): B senza PA, A con PA."""
    y, s, _, _ = eval_region(y_true, scores, mask)
    return _best_f1_pa(y, s) if pa else _best_f1(y, s)


def cells(y_true: np.ndarray, scores: np.ndarray, mask: np.ndarray, threshold: float) -> Dict[str, float]:
    """Le quattro celle (C2) alla soglia statica ``threshold``."""
    return {"A": oracle_f1(y_true, scores, mask, pa=True), "B": oracle_f1(y_true, scores, mask, pa=False),
            "C": thr_metrics(y_true, scores, threshold, mask, pa=False)["f1"],
            "D": thr_metrics(y_true, scores, threshold, mask, pa=True)["f1"]}


def metric_names(policy: str, pa: bool) -> Tuple[str, ...]:
    """Metriche della tabella ``thr`` per politica e PA (D-72 V10)."""
    if policy not in THRESHOLD_POLICIES:
        raise ValueError(f"politica di soglia {policy!r} non ammessa, ammesse {THRESHOLD_POLICIES}")
    if pa or policy == ORACLE:
        return ("f1",)
    return THR_METRICS
