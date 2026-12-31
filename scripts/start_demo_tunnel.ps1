<#
.SYNOPSIS
  OmniASR local PC backup demo runner with Cloudflare Tunnel (Windows).
  Runs FunASR / Faster-Whisper locally (automatically skips tinyasr wheel on Windows)
  and exposes the worker over a Cloudflare Quick Tunnel or optional Named Tunnel.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$ModelsDir = "",
    [string]$EnginesPath = "",
    [string[]]$InstallExtras = @(),
    [string]$CorsOrigins = "https://omniasr-demo-kaking.web.app,http://localhost:5173",
    [string]$DemoUiUrl = "https://omniasr-demo-kaking.web.app",
    [int]$MaxLoadedHeavyModels = 0,
    [int]$MaxConcurrentWs = 1,
    [int]$MaxUploadMb = 95,
    [string]$ApiToken = "",
    [switch]$DisableAuth,
    [string]$TunnelToken = "",
    [string]$PublicUrl = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ModelsDir) { $ModelsDir = Join-Path $RepoRoot "models" }
if (-not $EnginesPath) { $EnginesPath = Join-Path $RepoRoot "config\engines.example.yaml" }
if (-not $TunnelToken -and $env:CLOUDFLARE_TUNNEL_TOKEN) {
    $TunnelToken = $env:CLOUDFLARE_TUNNEL_TOKEN
}

$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $cfCmd) {
    Write-Error "cloudflared is not installed or not on PATH. Install with: winget install --id Cloudflare.cloudflared"
    exit 1
}

$VenvDir = Join-Path $RepoRoot "worker\.venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python virtualenv at $VenvDir..."
    python -m venv $VenvDir
}

if ($InstallExtras.Count -gt 0) {
    Write-Host "Installing worker core requirements..."
    & $VenvPip install -r (Join-Path $RepoRoot "worker\requirements-core.txt")

    foreach ($extra in $InstallExtras) {
        $normalized = $extra.Trim().ToLowerInvariant()
        if ($normalized -eq "tinyasr") {
            Write-Host "Skipping tinyasr wheel on Windows (prebuilt PyPI wheels are Linux x86-64 / macOS arm64 only). Use TinyASR WASM in browser or Docker on Linux."
            continue
        }
        $reqFile = Join-Path $RepoRoot "worker\requirements-$normalized.txt"
        if (Test-Path $reqFile) {
            Write-Host "Installing optional extra: $normalized ($reqFile)"
            & $VenvPip install -r $reqFile
        } else {
            Write-Warning "Unknown extras file skipped: $reqFile"
        }
    }
}

if ($MaxLoadedHeavyModels -le 0) {
    $hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    $MaxLoadedHeavyModels = if ($hasGpu) { 2 } else { 1 }
}

if (-not $DisableAuth -and -not $ApiToken) {
    $bytes = New-Object byte[] 24
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $ApiToken = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
}

$env:OFFLINE_MODE = "false"
$env:MODELS_DIR = $ModelsDir
$env:LANGUAGES_PATH = Join-Path $RepoRoot "config\languages.json"
$env:ENGINES_PATH = $EnginesPath
$env:CORS_ORIGINS = $CorsOrigins
$env:MAX_UPLOAD_MB = [string]$MaxUploadMb
$env:MAX_LOADED_HEAVY_MODELS = [string]$MaxLoadedHeavyModels
$env:MAX_CONCURRENT_WS = [string]$MaxConcurrentWs
if ($DisableAuth) {
    Remove-Item Env:WORKER_API_TOKEN -ErrorAction SilentlyContinue
    $ApiToken = ""
} else {
    $env:WORKER_API_TOKEN = $ApiToken
}

$WorkerLog = Join-Path $env:TEMP "omniasr_demo_worker.log"
$WorkerErrLog = Join-Path $env:TEMP "omniasr_demo_worker.err.log"
$TunnelLog = Join-Path $env:TEMP "omniasr_demo_cloudflared.log"
$TunnelErrLog = Join-Path $env:TEMP "omniasr_demo_cloudflared.err.log"
Remove-Item $WorkerLog, $WorkerErrLog, $TunnelLog, $TunnelErrLog -ErrorAction SilentlyContinue

$workerProc = $null
$cfProc = $null

try {
    Write-Host "Starting OmniASR worker at http://${BindHost}:${Port} (max_loaded_heavy_models=$MaxLoadedHeavyModels, cors=$CorsOrigins)..."
    $workerArgs = @(
        "-m", "uvicorn", "app.main:app",
        "--host", $BindHost,
        "--port", [string]$Port,
        "--ws-ping-interval", "20",
        "--ws-ping-timeout", "20"
    )
    $workerProc = Start-Process -FilePath $VenvPython `
        -ArgumentList $workerArgs `
        -WorkingDirectory (Join-Path $RepoRoot "worker") `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput $WorkerLog `
        -RedirectStandardError $WorkerErrLog

    $healthy = $false
    $headers = @{}
    if ($ApiToken) { $headers["Authorization"] = "Bearer $ApiToken" }
    for ($i = 0; $i -lt 45; $i++) {
        if ($workerProc.HasExited) { break }
        try {
            $resp = Invoke-WebRequest -Uri "http://${BindHost}:${Port}/api/health" -Headers $headers -TimeoutSec 3 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $healthy) {
        if (Test-Path $WorkerErrLog) { Get-Content $WorkerErrLog -Tail 40 }
        throw "Worker failed to pass /api/health within 45 seconds."
    }

    if ($TunnelToken) {
        Write-Host "Starting Cloudflare Named Tunnel (CLOUDFLARE_TUNNEL_TOKEN)..."
        $cfArgs = @("tunnel", "--no-autoupdate", "run", "--token", $TunnelToken)
    } else {
        Write-Host "Starting Cloudflare Quick Tunnel..."
        $cfArgs = @("tunnel", "--url", "http://${BindHost}:${Port}", "--no-autoupdate")
    }

    $cfProc = Start-Process -FilePath $cfCmd.Source `
        -ArgumentList $cfArgs `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput $TunnelLog `
        -RedirectStandardError $TunnelErrLog

    $tunnelUrl = ""
    if ($TunnelToken) {
        $tunnelUrl = $PublicUrl
    } else {
        for ($i = 0; $i -lt 30; $i++) {
            if ($cfProc.HasExited) { break }
            foreach ($logFile in @($TunnelLog, $TunnelErrLog)) {
                if (Test-Path $logFile) {
                    $content = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
                    if ($content -match "https://[a-z0-9-]+\.trycloudflare\.com") {
                        $tunnelUrl = $Matches[0]
                        break
                    }
                }
            }
            if ($tunnelUrl) { break }
            Start-Sleep -Seconds 1
        }
        if (-not $tunnelUrl) {
            if (Test-Path $TunnelErrLog) { Get-Content $TunnelErrLog -Tail 40 }
            throw "Timed out waiting for trycloudflare.com URL."
        }
    }

    $uiBase = $DemoUiUrl.Trim().TrimEnd('/')
    Write-Host ("=" * 72)
    Write-Host "OmniASR Local Demo Tunnel is LIVE"
    if ($tunnelUrl) {
        $encoded = [Uri]::EscapeDataString($tunnelUrl)
        Write-Host "  1-Click UI Link (no token in URL): ${uiBase}/?worker=${encoded}"
        Write-Host "  Tunnel URL:                        $tunnelUrl"
    } else {
        Write-Host "  Named Tunnel running (route configured in Cloudflare Zero Trust)."
    }
    if ($ApiToken) {
        Write-Host "  Bearer Token (paste separately):   $ApiToken"
    } else {
        Write-Host "  Bearer Token:                      (disabled)"
    }
    Write-Host "  CORS Allowed Origins:              $CorsOrigins"
    Write-Host ("-" * 72)
    Write-Host "Press Ctrl+C to stop both the worker and Cloudflare tunnel."
    Write-Host ("=" * 72)

    while (-not $workerProc.HasExited -and -not $cfProc.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    if ($cfProc -and -not $cfProc.HasExited) {
        Stop-Process -Id $cfProc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped cloudflared."
    }
    if ($workerProc -and -not $workerProc.HasExited) {
        Stop-Process -Id $workerProc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped uvicorn worker."
    }
}
