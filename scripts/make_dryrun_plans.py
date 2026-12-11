"""
Prova generale di F10 (passo 8f) su 2 macchine dev: config ``configs/experiments/f10_dryrun/`` e piano statistico
``configs/stats/f10_dryrun.yaml``, derivati dalle config e dai piani ufficiali. Il piano di analisi è quello ufficiale,
``configs/analysis/official.yaml``, usato così com'è (stessi livelli, ``n_past`` veri 720 e 1440).

Scopo: solo funzionamento e tempi degli stadi, MAI lettura delle metriche (regola della misura dei tempi di F9, nota
su D-42 del 2026-12-01). Store separato ``store_dryrun/``, mai ``store/`` né ``store_official/``.

Differenze dichiarate rispetto ai file ufficiali (e solo queste, controllate da ``tests/test_f10_dryrun_plans.py``):
  * config: ``experiment.name``, ``experiment.kind`` (exploratory), ``experiment.seeds`` (2 invece di 5),
    ``data.machines`` (2 macchine dev invece delle 22 eval), ``paths.store_root`` (store_dryrun);
  * piano statistico: ``stats`` (nome, kind exploratory, ``machine_role: dev``), ``inputs`` (config_sha256 delle
    config di prova), nomi degli esperimenti (``primary_experiment``, livelli ``preproc`` di RQ1b), ``rq2`` e ``rq3``
    nulli (obbligatorio con ``machine_role: dev``, D-76, ``src/stats/plan.py``).

    python scripts/make_dryrun_plans.py            # scrive i file che mancano o differiscono
    python scripts/make_dryrun_plans.py --check    # nessuna scrittura; codice 1 se un file manca o differisce

Sola lettura di file di configurazione (mai dataset/, store*/, results/); il registro dei file congelati non si tocca.
Codici di uscita: 0 file uguali (o scritti); 1 ``--check`` con file diversi o mancanti; 2 ingressi non validi.
"""

import argparse
import copy
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.stats import plan as sp  # noqa: E402
from src.tuning import official_plans as op  # noqa: E402
from src.utils import analysis_plan as ap  # noqa: E402
from src.utils import config as cfgmod  # noqa: E402
from src.utils import frozen  # noqa: E402
from src.utils.schema import ConfigError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS_REL = "configs/experiments/f10_dryrun"
STATS_REL = "configs/stats/f10_dryrun.yaml"
ANALYSIS_REL = op.ANALYSIS_REL                       # piano di analisi ufficiale, così com'è
NAMES = {"official": "f10_dryrun", "official_tau0": "f10_dryrun_tau0"}   # esperimento ufficiale → prova
KIND = "exploratory"
SEEDS = [42, 43]                                     # 2 seed: medie e seed_sd di stats esercitati
MACHINES = ["machine-1-7", "machine-2-6"]           # dev; 23.697 e 28.743 righe (docs/smd_lunghezze.md)
STORE_ROOT = "store_dryrun"
STATS_NAME = "f10_dryrun_stats"
MACHINE_ROLE = "dev"

# campi che possono differire dai file ufficiali (percorsi appiattiti)
CONFIG_DIFFERENCES = ("experiment.name", "experiment.kind", "experiment.seeds", "data.machines", "paths.store_root")
STATS_DIFFERENCES = ("stats", "inputs", "rq2", "rq3")   # più la rinomina degli esperimenti (rename_experiments)


def dev_machines(root: Path):
    return cfgmod.load_yaml_strict(root / op.DEV_REL)


def check_machines(root: Path) -> None:
    split = dev_machines(root)
    bad = [m for m in MACHINES if m not in split["dev"] or m in split["eval"]]
    if bad:
        raise ConfigError(f"macchine non dev secondo {op.DEV_REL}: {bad} (la prova usa solo macchine dev, D-08)")


def experiment_raw(root: Path, official_name: str) -> Dict[str, Any]:
    """Config ufficiale (testo del repository) con le sole differenze dichiarate."""
    raw = cfgmod.load_yaml_strict(root / op.EXPERIMENTS_REL / op.EXPERIMENTS[official_name])
    raw["experiment"].update(name=NAMES[official_name], kind=KIND, seeds=list(SEEDS))
    raw["data"]["machines"] = list(MACHINES)
    raw["paths"]["store_root"] = STORE_ROOT
    return raw


def rename_experiments(stats: Dict[str, Any], names: Mapping[str, str]) -> Dict[str, Any]:
    """Sostituisce i nomi degli esperimenti dove il piano statistico li usa come valori (inputs, primario, preproc)."""
    out = copy.deepcopy(stats)
    for inp in out["inputs"]:
        inp["experiment"] = names[inp["experiment"]]
    out["primary_experiment"] = names[out["primary_experiment"]]
    for blk in out["rq1b"]["blocks"]:
        if "preproc" in blk["factors"]:
            blk["factors"]["preproc"] = [names[x] for x in blk["factors"]["preproc"]]
        if blk["tau_reference"] is not None and "preproc" in blk["tau_reference"]:
            blk["tau_reference"]["preproc"] = names[blk["tau_reference"]["preproc"]]
    return out


def _resolved(root: Path, raw: Mapping[str, Any]):
    """Config risolta come la carica la CLI (base.yaml e configs/models della radice)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "exp.yaml"
        p.write_text(_dump(raw), encoding="utf-8")
        return frozen.load_experiment(root, p)


def build(root: Union[str, Path] = ROOT) -> Dict[str, Any]:
    """{"experiments": {nome: raw}, "stats": piano statistico di prova, "official_stats": piano ufficiale}."""
    root = Path(root)
    check_machines(root)
    src = op.load_sources(root)                       # config ufficiali uguali al generatore del passo 7
    official_files = op.generate(root)
    on_disk = (root / ANALYSIS_REL).read_text(encoding="utf-8") if (root / ANALYSIS_REL).is_file() else None
    if on_disk != official_files[ANALYSIS_REL]:
        raise ConfigError(f"{ANALYSIS_REL} diverso dall'uscita di scripts/make_official_plans.py (rigenerarlo prima)")
    plans = op.build_plans(src)                       # n_past veri (720, 1440)
    raws = {NAMES[n]: experiment_raw(root, n) for n in op.EXPERIMENTS}
    psha = ap.plan_sha256(ap.load_analysis_plan(root / ANALYSIS_REL))
    stats = rename_experiments(plans["stats"], NAMES)
    stats["stats"] = {"name": STATS_NAME, "kind": KIND, "machine_role": MACHINE_ROLE}
    stats["inputs"] = [{"experiment": n, "config_sha256": cfgmod.config_sha256(_resolved(root, r)), "plan_sha256": psha}
                       for n, r in raws.items()]
    stats["rq2"], stats["rq3"] = None, None           # obbligatorio con machine_role dev (D-76)
    sp.validate_stats_plan(copy.deepcopy(stats))
    return {"experiments": raws, "stats": stats, "official_stats": plans["stats"]}


def _dump(data: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(data), sort_keys=False, default_flow_style=None, allow_unicode=True, width=120)


_HEAD = ("# GENERATO da scripts/make_dryrun_plans.py (F10 passo 8f): non modificare a mano, si rigenera.",
         "# PROVA GENERALE su macchine dev: SOLO TEMPI e funzionamento, MAI lettura delle metriche (regola della misura",
         "# dei tempi di F9, nota su D-42 del 2026-12-01). Store separato store_dryrun/ (mai store/ né store_official/).")


def render_experiment(official_name: str, raw: Mapping[str, Any]) -> str:
    head = [*_HEAD,
            f"# Derivata da {op.EXPERIMENTS_REL}/{op.EXPERIMENTS[official_name]}; differenze dichiarate: "
            f"{', '.join(CONFIG_DIFFERENCES)}.",
            f"# Macchine dev {MACHINES} (configs/dev_machines.yaml), seed {SEEDS}.",
            f"# Piano di analisi: {ANALYSIS_REL} (ufficiale, così com'è)."]
    return "\n".join(head) + "\n" + _dump(raw)


def render_stats(stats: Mapping[str, Any]) -> str:
    head = [*_HEAD,
            "# Derivato dal piano statistico ufficiale (src/tuning/official_plans.py); differenze dichiarate: stats",
            "# (nome, kind exploratory, machine_role dev), inputs, nomi degli esperimenti (primary_experiment, preproc",
            "# di RQ1b), rq2 e rq3 nulli (obbligatorio con machine_role dev, D-76)."]
    return "\n".join(head) + "\n" + _dump(stats)


def generate(root: Union[str, Path] = ROOT) -> Dict[str, str]:
    """{percorso relativo: testo} dei file della prova."""
    b = build(root)
    inv = {v: k for k, v in NAMES.items()}
    files = {f"{EXPERIMENTS_REL}/{n}.yaml": render_experiment(inv[n], r) for n, r in b["experiments"].items()}
    files[STATS_REL] = render_stats(b["stats"])
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verifica senza scrivere (codice 1 se diversi)")
    parser.add_argument("--root", default=str(ROOT), help="radice con la cartella configs/ (predefinita: repository)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    try:
        files = generate(root)
    except (ConfigError, OSError, ValueError, KeyError) as exc:
        print(f"errore: ingressi non validi: {exc}", file=sys.stderr)
        return 2
    differ = [rel for rel, text in files.items()
              if not (root / rel).is_file() or (root / rel).read_text(encoding="utf-8") != text]
    if args.check:
        for rel in differ:
            print(f"diverso o mancante: {root / rel}")
        print("ok: file della prova uguali alle fonti" if not differ else f"{len(differ)} file da rigenerare")
        return 1 if differ else 0
    for rel in differ:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        with open(root / rel, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(files[rel])
        print(f"scritto: {root / rel}")
    print(f"{len(files)} file, {len(differ)} scritti, {len(files) - len(differ)} invariati")
    return 0


if __name__ == "__main__":
    sys.exit(main())
