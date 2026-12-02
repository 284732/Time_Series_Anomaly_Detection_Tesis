"""
Descrittori per macchina ricavati dai dati (D-43; F10 passo 3, note del passo 3 su D-43 e D-72): ``q_out`` e
``d_eff``, righe della tabella ``machines`` dello stadio di analisi. Funzione pura, senza label.

Scaler: sempre quello canonico (minmax su fit, τ = ``min_range`` = 0,02, nessun clip; D-40, D-65), anche quando
l'esperimento ne usa un altro (``official_tau0``): il descrittore è uno solo per macchina. Le costanti sono qui e non
nella config dell'esperimento; ``analyze`` le registra in ``analysis.json`` (D-72 C14) e un test le lega a
``configs/base.yaml``. Lo scaler si fitta solo sul segmento fit dell'esperimento (in ``legacy2`` il taglio storico);
es e cal non entrano mai.

``q_out``: quota di celle (istante × sensore) della regione valutata dello scenario ``primary`` del test
(``windows.eval_mask``, la stessa delle metriche) con z < −ε oppure z > u_j + ε, dove z = ``SMDScaler.transform(test)``
(float32, come lo vedono i modelli) e u_j è lo z del massimo su fit con la stessa trasformazione; disuguaglianze strette
e confronto in float64. Un valore del test uguale al minimo o al massimo di fit è dentro per costruzione; il
denominatore dei sensori con range < τ è float32(τ).

``d_eff``: rapporto di partecipazione (tr C)²/‖C‖²_F, C covarianza (ddof = 1) dei punti di fit scalati. Calcolo senza
BLAS (nessun prodotto matriciale, ``cov``, ``einsum``, ``linalg``): C_ij = Σ_t z_ti·z_tj/(T − 1) con prodotto elemento
per elemento e ``np.sum`` per le coppie i ≤ j (741 con 38 sensori); ‖C‖²_F = Σ_i C_ii² + 2·Σ_{i<j} C_ij², tracce e
norme con ``math.fsum`` (somma arrotondata esattamente: l'ordine non conta). Il risultato non dipende dai thread.
Con tr C = 0 (tutti i sensori costanti su fit, che con minmax valgono esattamente 0,0 dopo lo scaler) lo stato è
``undefined_zero_trace`` e ``d_eff`` è nullo: mai un valore di ripiego.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.data.segments import Segments
from src.data.windows import eval_mask
from src.pipeline.table_schema import D_EFF_STATUSES
from src.preprocessing.scaler import SMDScaler

DESCRIPTOR_SCALER_TYPE = "minmax"          # scaler canonico (D-40, D-65)
DESCRIPTOR_MIN_RANGE = 0.02                # τ canonico
DESCRIPTOR_CLIP = None
Q_OUT_EPSILON = 0.05                       # ε di D-43
D_EFF_DEFINED, D_EFF_UNDEFINED = D_EFF_STATUSES
CONSTANTS = {"descriptor_scaler_type": DESCRIPTOR_SCALER_TYPE, "descriptor_min_range": DESCRIPTOR_MIN_RANGE,
             "descriptor_clip": DESCRIPTOR_CLIP, "q_out_epsilon": Q_OUT_EPSILON}


@dataclass(frozen=True)
class MachineDescriptors:
    n_sensors: int
    n_fit_points: int
    n_test_cells: int
    n_out_cells: int
    q_out: float
    n_const_fit_sensors: int
    n_floor_sensors: int
    trace_cov: float
    d_eff: Optional[float]
    d_eff_status: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def canonical_scaler() -> SMDScaler:
    """Scaler canonico non fittato (costanti del modulo, mai la config dell'esperimento)."""
    return SMDScaler(scaler_type=DESCRIPTOR_SCALER_TYPE, clip=DESCRIPTOR_CLIP, min_range=DESCRIPTOR_MIN_RANGE)


def fit_segment(train: np.ndarray, segs: Segments) -> np.ndarray:
    """Punti del segmento fit (gli unici su cui si fitta lo scaler)."""
    return train[segs.fit.slice]


def n_pairs(n_sensors: int) -> int:
    """Coppie i ≤ j di C (diagonale compresa)."""
    return n_sensors * (n_sensors + 1) // 2


def participation_ratio(z_fit: np.ndarray) -> Tuple[float, Optional[float], str]:
    """(tr C, d_eff, stato) dai punti di fit scalati; ``d_eff`` nullo con tr C = 0."""
    z = np.asarray(z_fit, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2:
        raise ValueError(f"servono almeno 2 punti 2D di fit, trovato {z.shape}")
    zc = z - z.mean(axis=0)
    denom = float(z.shape[0] - 1)
    f = z.shape[1]
    diag, off = [], []
    for i in range(f):
        ci = zc[:, i]
        for j in range(i, f):
            c = float(np.sum(ci * zc[:, j])) / denom
            (diag if i == j else off).append(c)
    trace = math.fsum(diag)
    if trace == 0.0:
        return 0.0, None, D_EFF_UNDEFINED
    fro2 = math.fsum([c * c for c in diag] + [2.0 * c * c for c in off])
    return trace, trace * trace / fro2, D_EFF_DEFINED


def machine_descriptors(train: np.ndarray, test: np.ndarray, segs: Segments, window_size: int,
                        step: int) -> MachineDescriptors:
    """Descrittori di una macchina da train e test grezzi (nessuna label)."""
    train, test = np.asarray(train), np.asarray(test)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError(f"train {train.shape} e test {test.shape}: attesi 2D con gli stessi sensori")
    if len(train) != segs.n_train or len(test) != segs.n_test:
        raise ValueError(f"lunghezze di train/test ({len(train)}, {len(test)}) diverse da quelle dei segmenti "
                         f"({segs.n_train}, {segs.n_test})")
    fit = fit_segment(train, segs)
    scaler = canonical_scaler()
    scaler.fit(fit)
    z_fit = scaler.transform(fit)
    trace, d_eff, status = participation_ratio(z_fit)

    mask = eval_mask(len(test), window_size, step, "primary", segs.mode)
    z_test = scaler.transform(test[mask]).astype(np.float64)
    upper = scaler.transform(scaler.fit_max_[None, :]).astype(np.float64)[0]
    out = (z_test < -Q_OUT_EPSILON) | (z_test > upper + Q_OUT_EPSILON)
    n_cells = int(out.size)
    if n_cells == 0:
        raise ValueError("regione valutata del test vuota: q_out non definito")
    n_out = int(out.sum())
    return MachineDescriptors(
        n_sensors=int(train.shape[1]), n_fit_points=int(len(fit)), n_test_cells=n_cells, n_out_cells=n_out,
        q_out=n_out / n_cells, n_const_fit_sensors=int((scaler.fit_max_ == scaler.fit_min_).sum()),
        n_floor_sensors=int(scaler.near_constant_mask(DESCRIPTOR_MIN_RANGE).sum()), trace_cov=float(trace),
        d_eff=None if d_eff is None else float(d_eff), d_eff_status=status)
