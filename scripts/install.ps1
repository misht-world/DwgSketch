# Собирает и ставит DwgSketch для текущего пользователя (автозагрузка в AutoCAD 2021),
# создаёт %APPDATA%\DwgSketch\settings.json с путями к Python и движку (если файла ещё нет).
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
#   ... -NoBuild   (взять готовый dist\)
param([switch]$NoBuild, [switch]$SkipEngine)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$src = Join-Path $root 'dist\DwgSketch.bundle'

if (-not $SkipEngine -and -not (Test-Path (Join-Path $root 'engine\.venv\Scripts\python.exe'))) {
    & (Join-Path $PSScriptRoot 'setup-engine.ps1')
}
if (-not $NoBuild) { & (Join-Path $PSScriptRoot 'build-bundle.ps1') }
if (-not (Test-Path $src)) { throw "Bundle not found: $src" }
if (Get-Process acad -ErrorAction SilentlyContinue) { throw 'AutoCAD is running; close it and run the installer again.' }

$plugins = Join-Path $env:APPDATA 'Autodesk\ApplicationPlugins'
$target = Join-Path $plugins 'DwgSketch.bundle'
New-Item -ItemType Directory -Force $plugins | Out-Null
if (Test-Path $target) { Remove-Item $target -Recurse -Force }
Copy-Item $src $target -Recurse
Write-Host "Installed: $target"

$cfgDir = Join-Path $env:APPDATA 'DwgSketch'
$cfg = Join-Path $cfgDir 'settings.json'
if (-not (Test-Path $cfg)) {
    $engine = Join-Path $root 'engine'
    $py = Join-Path $engine '.venv\Scripts\python.exe'
    if (-not (Test-Path $py)) { $py = 'python' }
    New-Item -ItemType Directory -Force $cfgDir | Out-Null
    $json = [ordered]@{ pythonPath = $py; enginePath = $engine; style = 'engrave'; density = 'normal'; detail = 3 } | ConvertTo-Json
    [IO.File]::WriteAllText($cfg, $json, (New-Object Text.UTF8Encoding($false)))
    Write-Host "Settings: $cfg"
}
Write-Host 'Start AutoCAD, attach a raster (IMAGEATTACH) and type DWGSKETCH.'
