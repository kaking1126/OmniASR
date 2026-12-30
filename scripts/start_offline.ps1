<#
.SYNOPSIS
  OmniASR offline/local runner for Windows development hosts.
  Automatically skips the tinyasr PyPI wheel (Linux x86-64 / macOS arm64 only).
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$ModelsDir = "",
    [string]$EnginesPath = "",
    [string[]]$InstallExtras = @()
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ModelsDir) { $ModelsDir = Join-Path $RepoRoot "models" }
if (-not $EnginesPath) { $EnginesPath = Join-Path $RepoRoot "config\engines.example.yaml" }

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
} else {
    Write-Host "Note: tinyasr native wheel is automatically skipped on Windows; use TinyASR WASM in the browser or Linux Docker for native TinyASR."
}

$DistDir = Join-Path $RepoRoot "frontend\dist"
if (-not (Test-Path $DistDir)) {
    Write-Warning "$DistDir not found. Build the frontend first: cmd /c `"npm --prefix frontend run build`""
}

$env:OFFLINE_MODE = "true"
$env:HF_HUB_OFFLINE = "1"
$env:MODELSCOPE_OFFLINE = "1"
$env:MODELS_DIR = $ModelsDir
$env:LANGUAGES_PATH = Join-Path $RepoRoot "config\languages.json"
$env:ENGINES_PATH = $EnginesPath
$env:SERVE_FRONTEND_DIST = $DistDir

Write-Host "Starting OmniASR offline worker at http://${BindHost}:${Port} (models: $ModelsDir)"
Push-Location (Join-Path $RepoRoot "worker")
try {
    & $VenvPython -m uvicorn app.main:app --host $BindHost --port $Port
} finally {
    Pop-Location
}
