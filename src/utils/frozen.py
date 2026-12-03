"""
Registro dei file congelati di F10 (nota del 2026-12-02 su D-09, C5; piano F10, passo 6).

File versionato ``configs/frozen/registry.yaml`` (relativo a ``repo_root``), chiavi chiuse::

    format: 1
    complete: false                 # true solo all'ultimo commit di F10 (passo 9)
    experiments:                    # un elemento per esperimento ufficiale, nomi unici
      - name: official
        config: configs/experiments/official/official.yaml
        config_sha256: <64 hex>
        analysis_plan: configs/analysis/official.yaml     # null finché il piano di analisi non è congelato
        plan_sha256: <64 hex>                              # null insieme ad analysis_plan
    stats_plan:                     # null finché il piano statistico non è congelato
      path: configs/stats/official.yaml
      stats_plan_sha256: <64 hex>

Ordine di congelamento (config → piano di analisi → piano statistico) imposto dalla struttura: ``stats_plan`` non
nullo richiede tutti i piani di analisi; ``complete: true`` richiede ``stats_plan`` e almeno un esperimento.

«Hash del file» = hash canonico della forma risolta, lo stesso di D-73 P6: ``config_sha256`` (``base.yaml``,
``models/*.yaml`` ed esperimento uniti), ``plan_sha256``, ``stats_plan_sha256``.

Una sola radice (revisione di 6a, utente, 2026-12-03): registro, file registrati, ``configs/base.yaml`` e
``configs/models`` si risolvono tutti da ``repo_root`` (``load_experiment`` di questo modulo), sia in ``verify`` sia
nei controlli propri degli stadi, che ricaricano il file registrato e lo confrontano anche con l'oggetto in uso.
Gli stadi ``official`` caricano la config con ``load_experiment(repo_root, path)`` (passo 6b). La CLI passa
``repo_root`` = radice del codice, quindi in produzione i default di ``config.load_experiment`` coincidono.

Il registro non entra in nessun hash (``fit_key``, ``config_sha256``, ``plan_sha256``, ``stats_plan_sha256``,
``analysis_id``, ``stats_id``): lo leggono solo gli stadi ``kind: official``. Nessun import di torch (lo stadio di
statistica lo importa). Gli errori sono ``FrozenError`` (sottoclasse di ``ConfigError``: codice di uscita 2).
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from src.utils import analysis_plan as ap
from src.utils import config as cfgmod
from src.utils.schema import ConfigError, is_path_name

REGISTRY_RELPATH = "configs/frozen/registry.yaml"
REGISTRY_FORMAT = 1
OFFICIAL = "official"
TOP_KEYS = ("format", "complete", "experiments", "stats_plan")
EXPERIMENT_KEYS = ("name", "config", "config_sha256", "analysis_plan", "plan_sha256")
STATS_PLAN_KEYS = ("path", "stats_plan_sha256")
_SHA_RE = re.compile(r"[0-9a-f]{64}")


class FrozenError(ConfigError):
    """Registro dei file congelati assente, non valido, non completo o con hash diversi (codice 2)."""


class OfficialRefused(ConfigError):
    """Protezione di un run ``kind: official`` violata (passo 6b): flag, percorsi, cartella corrente, appaiamento,
    ruolo delle macchine, config passata come mappa (codice 2)."""


@dataclass(frozen=True)
class FrozenExperiment:
    name: str
    config: str
    config_sha256: str
    analysis_plan: Optional[str]
    plan_sha256: Optional[str]


@dataclass(frozen=True)
class FrozenStatsPlan:
    path: str
    stats_plan_sha256: str


@dataclass(frozen=True)
class FrozenRegistry:
    complete: bool
    experiments: Tuple[FrozenExperiment, ...]
    stats_plan: Optional[FrozenStatsPlan]

    def experiment(self, name: str) -> FrozenExperiment:
        for e in self.experiments:
            if e.name == name:
                return e
        raise FrozenError(f"registro dei file congelati: esperimento {name!r} non registrato (registrati: "
                          f"{[e.name for e in self.experiments]}; nota su D-09, C5)")


# ---------------------------------------------------------------- validazione (funzioni pure)
def _keys(d: Any, where: str, keys: Tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise FrozenError(f"{where}: attesa una mappa, trovato {type(d).__name__}")
    missing = [k for k in keys if k not in d]
    unknown = sorted(str(k) for k in d if k not in keys)
    if missing or unknown:
        raise FrozenError(f"{where}: chiavi mancanti {missing}, sconosciute {unknown} (ammesse {list(keys)})")
    return d


def _sha(v: Any, where: str) -> str:
    if not isinstance(v, str) or _SHA_RE.fullmatch(v) is None:
        raise FrozenError(f"{where}: atteso uno sha256 di 64 cifre esadecimali minuscole, trovato {v!r}")
    return v


def _relpath(v: Any, where: str) -> str:
    """Percorso relativo a ``repo_root``, separatore ``/``, senza ``..``, radice né lettera di unità."""
    if not isinstance(v, str) or not v or "\\" in v:
        raise FrozenError(f"{where}: atteso un percorso relativo con separatore '/', trovato {v!r}")
    pp, pw = PurePosixPath(v), PureWindowsPath(v)
    if pp.is_absolute() or pw.is_absolute() or pw.anchor or ".." in pp.parts or str(pp) != v or v.endswith("/"):
        raise FrozenError(f"{where}: atteso un percorso relativo normalizzato dentro il repository, trovato {v!r}")
    return v


def _experiment(d: Any, where: str) -> FrozenExperiment:
    d = _keys(d, where, EXPERIMENT_KEYS)
    if not is_path_name(d["name"]):
        raise FrozenError(f"{where}.name: nome di esperimento non valido {d['name']!r}")
    plan_path, plan_sha = d["analysis_plan"], d["plan_sha256"]
    if (plan_path is None) != (plan_sha is None):
        raise FrozenError(f"{where}: analysis_plan e plan_sha256 sono entrambi null o entrambi presenti")
    return FrozenExperiment(
        name=d["name"], config=_relpath(d["config"], f"{where}.config"),
        config_sha256=_sha(d["config_sha256"], f"{where}.config_sha256"),
        analysis_plan=None if plan_path is None else _relpath(plan_path, f"{where}.analysis_plan"),
        plan_sha256=None if plan_sha is None else _sha(plan_sha, f"{where}.plan_sha256"))


def parse_registry(raw: Any) -> FrozenRegistry:
    """Valida il contenuto del registro (mappa letta dal YAML). Funzione pura: non legge altri file."""
    where = "registro dei file congelati"
    d = _keys(raw, where, TOP_KEYS)
    if type(d["format"]) is not int or d["format"] != REGISTRY_FORMAT:
        raise FrozenError(f"{where}.format: atteso {REGISTRY_FORMAT}, trovato {d['format']!r}")
    if not isinstance(d["complete"], bool):
        raise FrozenError(f"{where}.complete: atteso true o false, trovato {d['complete']!r}")
    if not isinstance(d["experiments"], list):
        raise FrozenError(f"{where}.experiments: attesa una lista, trovato {d['experiments']!r}")
    exps = tuple(_experiment(e, f"{where}.experiments[{i}]") for i, e in enumerate(d["experiments"]))
    for field in ("name", "config"):
        values = [getattr(e, field) for e in exps]
        dup = sorted({v for v in values if values.count(v) > 1})
        if dup:
            raise FrozenError(f"{where}.experiments: {field} duplicati {dup}")
    sp_raw = d["stats_plan"]
    stats_plan = None
    if sp_raw is not None:
        s = _keys(sp_raw, f"{where}.stats_plan", STATS_PLAN_KEYS)
        stats_plan = FrozenStatsPlan(path=_relpath(s["path"], f"{where}.stats_plan.path"),
                                     stats_plan_sha256=_sha(s["stats_plan_sha256"],
                                                            f"{where}.stats_plan.stats_plan_sha256"))
        missing = [e.name for e in exps if e.plan_sha256 is None]
        if not exps or missing:
            raise FrozenError(f"{where}: stats_plan presente prima dei piani di analisi (esperimenti senza "
                              f"plan_sha256: {missing}; ordine config → piano di analisi → piano statistico)")
    if d["complete"] and stats_plan is None:
        raise FrozenError(f"{where}: complete: true richiede stats_plan e tutti gli esperimenti con il loro piano")
    # un file ha un solo ruolo; lo stesso piano di analisi può servire più esperimenti
    roles = [{e.config for e in exps}, {e.analysis_plan for e in exps if e.analysis_plan is not None},
             {stats_plan.path} if stats_plan is not None else set()]
    dup = sorted(set.union(*(a & b for i, a in enumerate(roles) for b in roles[i + 1:])))
    if dup:
        raise FrozenError(f"{where}: lo stesso file registrato con più ruoli {dup}")
    return FrozenRegistry(complete=d["complete"], experiments=exps, stats_plan=stats_plan)


# ---------------------------------------------------------------- lettura e verifica dei file
def registry_path(repo_root: Union[str, Path]) -> Path:
    return Path(repo_root) / REGISTRY_RELPATH


def load_registry(repo_root: Union[str, Path]) -> FrozenRegistry:
    """Legge e valida il registro; assente o non valido → ``FrozenError``."""
    path = registry_path(repo_root)
    if not path.is_file():
        raise FrozenError(f"registro dei file congelati assente ({path}): kind: official non può partire (nota su "
                          "D-09, C5)")
    try:
        raw = cfgmod.load_yaml_strict(path)
    except FrozenError:
        raise
    except Exception as exc:                       # YAML non valido o chiave duplicata
        raise FrozenError(f"registro dei file congelati non leggibile ({path}): {exc}") from None
    try:
        return parse_registry(raw)
    except FrozenError as exc:
        raise FrozenError(f"{path}: {exc}") from None


def base_path(repo_root: Union[str, Path]) -> Path:
    return Path(repo_root) / "configs" / "base.yaml"


def models_dir(repo_root: Union[str, Path]) -> Path:
    return Path(repo_root) / "configs" / "models"


def load_experiment(repo_root: Union[str, Path], path: Union[str, Path]):
    """Config risolta con ``base.yaml`` e ``configs/models`` di ``repo_root`` (una sola radice con il registro)."""
    return cfgmod.load_experiment(path, base_path=base_path(repo_root), models_dir=models_dir(repo_root))


def _load_config(repo_root: Path, rel: str):
    path = repo_root / rel
    if not path.is_file():
        raise FrozenError(f"config registrata inesistente: {path}")
    return load_experiment(repo_root, path)


def verify_files(repo_root: Union[str, Path], reg: FrozenRegistry) -> None:
    """Ricarica ogni file registrato (voci non nulle) e confronta lo hash; controlla nomi, kind e coerenza tra gli
    ``inputs`` del piano statistico e gli esperimenti registrati. Non richiede ``complete`` (test del registro reale)."""
    from src.stats import plan as sp               # import tardivo: src.stats importa moduli di src.utils
    root = Path(repo_root)
    failures = []
    for e in reg.experiments:
        try:
            cfg = _load_config(root, e.config)
        except ConfigError as exc:
            failures.append(f"{e.name}: config {e.config} non caricabile: {exc}")
        else:
            got = cfgmod.config_sha256(cfg)
            if got != e.config_sha256:
                failures.append(f"{e.name}: config_sha256 di {e.config} = {got}, registrato {e.config_sha256}")
            if cfg.name != e.name:
                failures.append(f"{e.name}: {e.config} dichiara experiment.name {cfg.name!r}")
            if cfg.kind != OFFICIAL:
                failures.append(f"{e.name}: {e.config} dichiara experiment.kind {cfg.kind!r}, atteso {OFFICIAL!r}")
        if e.analysis_plan is not None:
            try:
                got = ap.plan_sha256(ap.load_analysis_plan(root / e.analysis_plan))
            except ConfigError as exc:
                failures.append(f"{e.name}: piano di analisi {e.analysis_plan} non caricabile: {exc}")
            else:
                if got != e.plan_sha256:
                    failures.append(f"{e.name}: plan_sha256 di {e.analysis_plan} = {got}, registrato {e.plan_sha256}")
    if reg.stats_plan is not None:
        s = reg.stats_plan
        try:
            plan = sp.load_stats_plan(root / s.path)
        except ConfigError as exc:
            failures.append(f"piano statistico {s.path} non caricabile: {exc}")
        else:
            got = sp.stats_plan_sha256(plan)
            if got != s.stats_plan_sha256:
                failures.append(f"stats_plan_sha256 di {s.path} = {got}, registrato {s.stats_plan_sha256}")
            if plan.kind != OFFICIAL:
                failures.append(f"{s.path}: stats.kind {plan.kind!r}, atteso {OFFICIAL!r}")
            declared = {i["experiment"]: (i["config_sha256"], i["plan_sha256"]) for i in plan.data["inputs"]}
            registered = {e.name: (e.config_sha256, e.plan_sha256) for e in reg.experiments}
            if declared != registered:
                failures.append(f"{s.path}: inputs {declared} diversi dagli esperimenti registrati {registered} "
                                "(D-73 P6)")
    if failures:
        raise FrozenError("registro dei file congelati incoerente con i file:\n  " + "\n  ".join(failures))


def verify(repo_root: Union[str, Path]) -> FrozenRegistry:
    """Controllo d'avvio di ogni stadio ``kind: official``: registro presente, valido e ``complete``, ogni file
    registrato con lo hash registrato (verifica completa a ogni stadio: costa poco e non legge dati)."""
    reg = load_registry(repo_root)
    if not reg.complete:
        raise FrozenError(f"registro dei file congelati non completo ({registry_path(repo_root)}: complete: false): "
                          "kind: official parte solo dopo il congelamento di F10 (nota su D-09, C5)")
    verify_files(repo_root, reg)
    return reg


# ---------------------------------------------------------------- controlli propri di ogni stadio
def _same(what: str, in_use: str, registered: Optional[str], on_disk: Optional[str], where: Optional[str]) -> None:
    """Oggetto in uso = voce del registro = file registrato ricaricato da ``repo_root``."""
    if registered is None or not (in_use == registered == on_disk):
        raise FrozenError(f"{what}: in uso {in_use}, registrato {registered}, file {where} ricaricato da repo_root "
                          f"{on_disk} (nota su D-09, C5)")


def check_experiment(reg: FrozenRegistry, cfg, repo_root: Union[str, Path]) -> FrozenExperiment:
    """``fit`` (e ``analyze``): la config in uso, la voce registrata con il suo nome e il file registrato ricaricato
    da ``repo_root`` hanno lo stesso ``config_sha256``."""
    e = reg.experiment(cfg.name)
    on_disk = cfgmod.config_sha256(_load_config(Path(repo_root), e.config))
    _same(f"{cfg.name}: config_sha256", cfgmod.config_sha256(cfg), e.config_sha256, on_disk, e.config)
    return e


def check_analysis_plan(reg: FrozenRegistry, cfg, plan, repo_root: Union[str, Path]) -> FrozenExperiment:
    """``analyze``: config e piano di analisi registrati per l'esperimento, con la stessa regola."""
    e = check_experiment(reg, cfg, repo_root)
    on_disk = None if e.analysis_plan is None else         ap.plan_sha256(ap.load_analysis_plan(Path(repo_root) / e.analysis_plan))
    _same(f"{cfg.name}: plan_sha256", ap.plan_sha256(plan), e.plan_sha256, on_disk, e.analysis_plan)
    return e


def check_stats_plan(reg: FrozenRegistry, plan, repo_root: Union[str, Path]) -> FrozenStatsPlan:
    """``stats``: piano statistico in uso, voce registrata e file ricaricato da ``repo_root`` coincidono (gli
    ``inputs`` sono verificati da ``verify``)."""
    from src.stats import plan as sp
    s = reg.stats_plan
    on_disk = None if s is None else sp.stats_plan_sha256(sp.load_stats_plan(Path(repo_root) / s.path))
    _same("stats_plan_sha256", sp.stats_plan_sha256(plan), None if s is None else s.stats_plan_sha256, on_disk,
          None if s is None else s.path)
    return s


def as_dict(reg: FrozenRegistry) -> Dict[str, Any]:
    """Forma YAML del registro (per i test e per scrivere le voci al congelamento)."""
    return {"format": REGISTRY_FORMAT, "complete": reg.complete,
            "experiments": [{"name": e.name, "config": e.config, "config_sha256": e.config_sha256,
                             "analysis_plan": e.analysis_plan, "plan_sha256": e.plan_sha256}
                            for e in reg.experiments],
            "stats_plan": None if reg.stats_plan is None else
            {"path": reg.stats_plan.path, "stats_plan_sha256": reg.stats_plan.stats_plan_sha256}}


# ---------------------------------------------------------------- protezioni dei run official (passo 6b)
ALLOW_EVAL_FLAG = "--allow-eval-machines"


def stage_config(spec, repo_root: Union[str, Path]):
    """Config di uno stadio: con ``kind`` diverso da ``official`` quella di ``fit_plan.validated_config`` (invariato);
    con ``official`` la config si ricarica con ``load_experiment(repo_root, path)`` (una sola radice con il registro)
    e deve essere un file: una mappa non ha un file da confrontare con il registro."""
    from src.pipeline.fit_plan import validated_config
    cfg = validated_config(spec)
    if cfg.kind != OFFICIAL:
        return cfg
    if not isinstance(spec, (str, Path)):
        raise OfficialRefused("kind: official: la config si passa come file YAML (percorso), non come mappa: si "
                              "ricarica da repo_root e si confronta con il registro dei file congelati (nota su D-09)")
    return load_experiment(repo_root, spec)


def _outside_repo(v: str) -> bool:
    """Percorso assoluto, con radice o lettera di unità (anche ``C:x``), oppure con ``..`` (P-a)."""
    pp, pw = PurePosixPath(v), PureWindowsPath(v)
    return pp.is_absolute() or pw.is_absolute() or bool(pw.anchor) or ".." in pw.parts


def check_official_config(cfg, repo_root: Union[str, Path]) -> None:
    """Controlli puri della config di un run official (nessun dato, nessun registro):
      * ``paths.store_root`` e ``data.data_dir`` relativi, senza ``..`` (D-73, nota del passo 11; P-a);
      * cartella corrente = ``repo_root``: i percorsi relativi si risolvono contro la cartella corrente (P-b);
      * ogni AE addestrato insieme al suo ``*_untrained`` in ``run_models``, e viceversa (D-69, nota del 2026-11-20).
    Tutti i problemi in un solo ``OfficialRefused``."""
    from src.utils.schema import MODEL_SCHEMAS
    failures = []
    for field, value in (("paths.store_root", cfg.store_root), ("data.data_dir", cfg.data.data_dir)):
        if _outside_repo(value):
            failures.append(f"{field} = {value!r}: con kind: official è ammesso solo un percorso relativo senza '..' "
                            "(P-a)")
    cwd, root = Path.cwd().resolve(), Path(repo_root).resolve()
    if os.path.normcase(str(cwd)) != os.path.normcase(str(root)):
        failures.append(f"cartella corrente {cwd} diversa da repo_root {root}: i percorsi relativi della config "
                        "risolverebbero fuori dal repository (P-b)")
    run_models = set(cfg.run_models)
    for name, schema in sorted(MODEL_SCHEMAS.items()):
        trained = schema.untrained_of
        if trained is not None and (trained in run_models) != (name in run_models):
            present, missing = (trained, name) if trained in run_models else (name, trained)
            failures.append(f"run_models: {present} senza {missing}: con kind: official ogni AE compare insieme al suo "
                            "AE non addestrato (D-69)")
    if failures:
        raise OfficialRefused(f"{cfg.name}: protezioni di kind: official violate:\n  " + "\n  ".join(failures))


def check_clean_tree(repo_root: Union[str, Path]) -> None:
    """Albero git pulito e verificabile, controllato in anticipo (prima di leggere i dati e di creare lo store con il
    lock). ``Store.begin_run`` lo ricontrolla sotto il lock: questo non lo sostituisce."""
    from src.utils.provenance import git_state
    git = git_state(repo_root)
    if not git["ok"]:
        raise OfficialRefused(f"run ufficiale rifiutato: stato git non verificabile ({git['error']})")
    if git["dirty"]:
        raise OfficialRefused("run ufficiale rifiutato: albero git modificato:\n  " + "\n  ".join(git["changed_files"]))


def check_official_start(cfg, repo_root: Union[str, Path], allow_eval_machines: bool, stage: str) -> FrozenRegistry:
    """Avvio di ``fit`` e ``analyze`` official, prima di ogni lettura di dati e di ogni scrittura: flag (nota su D-08),
    controlli puri della config, albero git, registro (``verify``) e voce della config. Restituisce il registro."""
    if allow_eval_machines:
        raise OfficialRefused(f"{stage}: {ALLOW_EVAL_FLAG} non è ammesso con kind: official (nota su D-08)")
    check_official_config(cfg, repo_root)
    check_clean_tree(repo_root)
    reg = verify(repo_root)
    check_experiment(reg, cfg, repo_root)
    return reg


def non_eval_refusal(stage: str, machines, role_of) -> Optional[str]:
    """Messaggio di rifiuto, oppure None: con ``kind: official`` ogni macchina ha ruolo ``eval`` (D-08). Ruolo nullo =
    dataset senza ``split_file``: nessuna prova che la macchina sia di valutazione (P-c)."""
    roles = {m: role_of(m) for m in machines}
    dev = sorted(m for m, r in roles.items() if r == "dev")
    unknown = sorted(m for m, r in roles.items() if r not in ("dev", "eval"))
    if not dev and not unknown:
        return None
    parts = []
    if dev:
        parts.append(f"macchine di sviluppo {dev}")
    if unknown:
        parts.append(f"macchine senza ruolo {unknown} (dataset senza split_file, P-c)")
    return f"{stage}: {' e '.join(parts)} in un esperimento kind: official: ammesse solo macchine eval (D-08)"
