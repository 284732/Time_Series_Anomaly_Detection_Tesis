# Catena dei run ufficiali di F11 (F10 passo 9a; piano del passo 9 approvato dall'utente il 2026-12-11).
#
# Passi, in ordine: fit e analyze di official, poi fit e analyze di official_tau0 (stats e report a parte).
# Uso, dalla radice del repository, con albero git pulito:
#   powershell -ExecutionPolicy Bypass -File scripts\f11_chain.ps1                 # dall'inizio
#   powershell -ExecutionPolicy Bypass -File scripts\f11_chain.ps1 -From <passo>   # ripresa da un passo
#
# Regole (decisioni dell'utente del 2026-12-11; regola del codice 1 rivista al passo 9c-bis, 2026-12-12):
#   * codice 0 di un passo: si prosegue;
#   * codice 1: si prosegue solo se il log del passo contiene esattamente una riga di riepilogo valida della CLI
#     (fit: "run <id>: fitted N, skipped M, failed K"; analyze: "analisi <id> pubblicata in ... (run <id>): ...
#     (failed K); ...") con K >= 1 (alcuni fit falliti, esclusi da D-44). Altrimenti e' un crash (eccezione non
#     gestita, che Python chiude con 1): riga "STOP at <passo> exit=1 crash" e arresto con codice 5;
#   * qualunque altro codice (2 rifiuto o dati non validi, 3 store bloccato, 4 pubblicazione non riuscita,
#     130 interruzione, ...): arresto;
#   * la riga END di ogni passo annota "run=<id> failed=<K>" dal riepilogo, oppure "summary=missing" se non c'e'
#     esattamente un riepilogo valido (solo annotazione: con il codice 0 non ferma la catena);
#   * prima di partire: cartella corrente = radice del repository, albero pulito, nessuna variabile *_NUM_THREADS,
#     cartella dei log assente (con -From può esistere: la ripresa aggiunge ai log);
#   * con -From si salva prima l'elenco dei fit falliti presenti nello store (meta.json con status failed), che il
#     rilancio rifà: reports_local\f11\failed_before_<passo>.csv (dichiarazione precisa, D-44 e D-70).
# Codice d'uscita dello script: 2 se un controllo iniziale non passa; 5 se un passo ha dato 1 senza riepilogo valido
# (crash; la CLI non usa 5); altrimenti il codice del passo che ha fermato la catena; altrimenti 1 se almeno un passo
# ha dato 1, 0 se tutti 0.
# Messaggi stampati solo in ASCII (console di PowerShell 5.1).
# Scritture: solo nella cartella dei log (esclusa da git) e, attraverso la CLI, nello store official.
#
# -Python e -LogDir servono ai test (interprete finto, cartella temporanea); i valori predefiniti sono quelli di F11.

param(
    [string]$From = "fit_official",
    [string]$Python = "C:\Users\predi\venvs\smd_m1\Scripts\python.exe",
    [string]$LogDir = "reports_local\f11",
    [string]$StoreRoot = "store_official"
)

$ErrorActionPreference = "Continue"     # "Stop" con 2>$null su un eseguibile nativo fallisce in PowerShell 5.1

$Steps = @("fit_official", "analyze_official", "fit_official_tau0", "analyze_official_tau0")
$Plan = "configs/analysis/official.yaml"
$Config = @{
    "official"      = "configs/experiments/official/official.yaml"
    "official_tau0" = "configs/experiments/official/official_tau0.yaml"
}
$Commands = @{
    "fit_official"          = "fit $($Config['official'])"
    "analyze_official"      = "analyze $($Config['official']) $Plan"
    "fit_official_tau0"     = "fit $($Config['official_tau0'])"
    "analyze_official_tau0" = "analyze $($Config['official_tau0']) $Plan"
}

# Riga di riepilogo stampata dalla CLI come ultima azione di un comando riuscito (src/cli.py, cmd_fit e cmd_analyze):
# gruppo 1 = run_id, gruppo 2 = K fit falliti. Ancorate, maiuscole e minuscole distinte; solo ASCII.
$Summary = @{
    "fit"     = '^run (\d{8}T\d{6}-[0-9a-f]{8}): fitted \d+, skipped \d+, failed (\d+)$'
    "analyze" = '^analisi [0-9a-f]{12} pubblicata in .+ \(run (\d{8}T\d{6}-[0-9a-f]{8})\): righe free \d+, thr \d+, fits \d+ \(failed (\d+)\); righe NaN \d+; righe legacy \d+$'
}
$CrashExit = 5

function Get-Summary([string]$Path, [string]$Stage) {
    # Riepilogo nel log del passo: esattamente una riga valida, altrimenti $null. Il log e' l'uscita rediretta della
    # CLI (cp1252 senza PYTHONIOENCODING); le righe cercate sono ASCII.
    $found = @()
    if (Test-Path -LiteralPath $Path) {
        $full = (Resolve-Path -LiteralPath $Path).ProviderPath
        foreach ($line in [IO.File]::ReadAllLines($full, [Text.Encoding]::GetEncoding(1252))) {
            $m = [regex]::Match($line, $Summary[$Stage])
            if ($m.Success) { $found += [pscustomobject]@{ Run = $m.Groups[1].Value; Failed = [int64]$m.Groups[2].Value } }
        }
    }
    if ($found.Count -ne 1) { return $null }
    return $found[0]
}

function Write-Refusal([string]$Message) {
    [Console]::Error.WriteLine("[f11_chain] rifiutato: $Message")
    exit 2
}

function Get-Stamp { (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss") }

# ---------------------------------------------------------------- controlli iniziali (nessuna scrittura)
if ($Steps -notcontains $From) {
    Write-Refusal "-From '$From' sconosciuto; passi ammessi: $($Steps -join ', ')"
}
$fromGiven = $PSBoundParameters.ContainsKey("From")

$top = (& git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $top) {
    Write-Refusal "la cartella corrente e' fuori da un repository git"
}
$here = (Get-Location).ProviderPath
if ([IO.Path]::GetFullPath($top).TrimEnd('\', '/').ToLowerInvariant() -ne
    [IO.Path]::GetFullPath($here).TrimEnd('\', '/').ToLowerInvariant()) {
    Write-Refusal "cartella corrente $here diversa dalla radice del repository $top (P-b)"
}
$dirty = (& git status --porcelain --untracked-files=all)
if ($LASTEXITCODE -ne 0) { Write-Refusal "git status non riuscito" }
if ($dirty) { Write-Refusal "albero git modificato:`n$($dirty -join "`n")" }

$threads = @(Get-ChildItem env: | Where-Object { $_.Name -like "*_NUM_THREADS" })
if ($threads.Count -gt 0) {
    Write-Refusal "variabili impostate: $(($threads | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ', ')"
}
if ((Test-Path $LogDir) -and -not $fromGiven) {
    Write-Refusal "la cartella dei log $LogDir esiste: per riprendere usare -From <passo>"
}
if (-not (Test-Path $Python)) { Write-Refusal "interprete inesistente: $Python" }

# ---------------------------------------------------------------- avvio
New-Item -ItemType Directory -Force $LogDir | Out-Null
$status = Join-Path $LogDir "chain_status.txt"
$commit = (& git rev-parse HEAD)
Add-Content -Path $status -Value "$(Get-Stamp) CHAIN from=$From commit=$commit"

if ($fromGiven) {
    # fit falliti presenti ora nello store: il rilancio li rifà (decisione 4 del 2026-12-11)
    $rows = @()
    $fits = Join-Path $StoreRoot "fits"
    if (Test-Path $fits) {
        foreach ($meta in Get-ChildItem -Path $fits -Filter "meta.json" -Recurse -File) {
            $m = Get-Content -Raw -Encoding UTF8 $meta.FullName | ConvertFrom-Json
            if ($m.status -eq "failed") {
                $msg = ""
                if ($m.error.message) { $msg = ($m.error.message -split "`n")[0] }
                $rows += [pscustomobject]@{
                    fit_key = $meta.Directory.Name; experiment = $m.created_by.experiment
                    run_id = $m.created_by.run_id; machine = $m.machine; model = $m.model.name
                    seed = $m.seed.key_seed; phase = $m.error.phase; error_type = $m.error.type; error = $msg
                }
            }
        }
    }
    $snap = Join-Path $LogDir "failed_before_$From.csv"
    $header = "fit_key,experiment,run_id,machine,model,seed,phase,error_type,error"
    if ($rows.Count -gt 0) {
        $rows | Sort-Object fit_key | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $snap
    } else {
        Set-Content -Path $snap -Value $header -Encoding UTF8
    }
    Add-Content -Path $status -Value "$(Get-Stamp) FAILED_BEFORE $From n=$($rows.Count) file=$snap"
}

# ---------------------------------------------------------------- passi
$final = 0
foreach ($step in $Steps[$Steps.IndexOf($From)..($Steps.Count - 1)]) {
    $log = Join-Path $LogDir "$step.log"
    $n = 2
    while (Test-Path $log) { $log = Join-Path $LogDir "$step.$n.log"; $n++ }      # una ripresa non sovrascrive
    Add-Content -Path $status -Value "$(Get-Stamp) START $step log=$log"
    # cmd: codice d'uscita e byte dell'uscita senza i record d'errore di PowerShell 5.1
    & cmd.exe /d /s /c "`"`"$Python`" -m src.cli $($Commands[$step]) > `"$log`" 2>&1`""
    $rc = $LASTEXITCODE
    $stage = $step.Split("_")[0]                                   # fit o analyze
    $sum = Get-Summary $log $stage
    if ($sum) { $note = "run=$($sum.Run) failed=$($sum.Failed)" } else { $note = "summary=missing" }
    Add-Content -Path $status -Value "$(Get-Stamp) END $step exit=$rc $note"
    if ($rc -eq 1) {
        if ($sum -and $sum.Failed -ge 1) { $final = 1; continue }
        Add-Content -Path $status -Value "$(Get-Stamp) STOP at $step exit=1 crash"
        exit $CrashExit
    }
    if ($rc -ne 0) {
        Add-Content -Path $status -Value "$(Get-Stamp) STOP at $step exit=$rc"
        exit $rc
    }
}
Add-Content -Path $status -Value "$(Get-Stamp) DONE exit=$final"
exit $final
