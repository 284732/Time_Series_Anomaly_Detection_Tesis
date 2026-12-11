# Catena dei run ufficiali di F11 (F10 passo 9a; piano del passo 9 approvato dall'utente il 2026-12-11).
#
# Passi, in ordine: fit e analyze di official, poi fit e analyze di official_tau0 (stats e report a parte).
# Uso, dalla radice del repository, con albero git pulito:
#   powershell -ExecutionPolicy Bypass -File scripts\f11_chain.ps1                 # dall'inizio
#   powershell -ExecutionPolicy Bypass -File scripts\f11_chain.ps1 -From <passo>   # ripresa da un passo
#
# Regole (decisioni dell'utente del 2026-12-11):
#   * codice 0 o 1 di un passo: si prosegue (1 = alcuni fit falliti, esclusi da D-44); qualunque altro codice
#     (2 rifiuto o dati non validi, 3 store bloccato, 4 pubblicazione non riuscita, 130 interruzione, ...): arresto;
#   * prima di partire: cartella corrente = radice del repository, albero pulito, nessuna variabile *_NUM_THREADS,
#     cartella dei log assente (con -From può esistere: la ripresa aggiunge ai log);
#   * con -From si salva prima l'elenco dei fit falliti presenti nello store (meta.json con status failed), che il
#     rilancio rifà: reports_local\f11\failed_before_<passo>.csv (dichiarazione precisa, D-44 e D-70).
# Codice d'uscita dello script: 2 se un controllo iniziale non passa; il codice del passo che ha fermato la catena;
# altrimenti 1 se almeno un passo ha dato 1, 0 se tutti 0.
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
    Add-Content -Path $status -Value "$(Get-Stamp) END $step exit=$rc"
    if ($rc -eq 1) { $final = 1; continue }
    if ($rc -ne 0) {
        Add-Content -Path $status -Value "$(Get-Stamp) STOP at $step exit=$rc"
        exit $rc
    }
}
Add-Content -Path $status -Value "$(Get-Stamp) DONE exit=$final"
exit $final
