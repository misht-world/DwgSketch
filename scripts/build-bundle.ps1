# Собирает плагин и пакет dist\DwgSketch.bundle.
#   powershell -ExecutionPolicy Bypass -File scripts\build-bundle.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$proj = Join-Path $root 'src\DwgSketch.Acad\DwgSketch.Acad.csproj'

$version = ([xml](Get-Content (Join-Path $root 'Directory.Build.props') -Raw)).Project.PropertyGroup.Version |
    Where-Object { $_ } | Select-Object -First 1
if ($version -notmatch '^(\d+\.\d+\.\d+)(-[0-9A-Za-z.]+)?$') { throw "Bad version '$version'" }
$appVersion = $Matches[1]

dotnet build $proj -c Release
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }

$out = Join-Path $root 'src\DwgSketch.Acad\bin\Release\net48'
$bundle = Join-Path $root 'dist\DwgSketch.bundle'
if (Test-Path $bundle) { Remove-Item $bundle -Recurse -Force }
$contents = Join-Path $bundle 'Contents\Win64\net48'
New-Item -ItemType Directory -Force $contents | Out-Null
Copy-Item (Join-Path $out 'DwgSketch.Acad.dll'), (Join-Path $out 'DwgSketch.Core.dll') $contents

$manifest = Get-Content (Join-Path $root 'bundle\PackageContents.xml') -Raw -Encoding UTF8
$manifest = $manifest -replace 'AppVersion="[^"]*"', "AppVersion=`"$appVersion`""
[IO.File]::WriteAllText((Join-Path $bundle 'PackageContents.xml'), $manifest, (New-Object Text.UTF8Encoding($false)))
Write-Host "Bundle: $bundle (v$version)"

# Релизный архив: bundle + исходники движка (без .venv и снапшотов) + скрипты установки + документация.
$stage = Join-Path $root "dist\DwgSketch-v$version"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force (Join-Path $stage 'dist') | Out-Null
Copy-Item $bundle (Join-Path $stage 'dist') -Recurse
Copy-Item (Join-Path $root 'scripts') $stage -Recurse -Exclude 'release'
Get-ChildItem (Join-Path $stage 'scripts') -Filter 'build-bundle.ps1' | Remove-Item
New-Item -ItemType Directory -Force (Join-Path $stage 'engine') | Out-Null
Copy-Item (Join-Path $root 'engine\dwgsketch_engine') (Join-Path $stage 'engine') -Recurse -Exclude '__pycache__'
Copy-Item (Join-Path $root 'engine\pyproject.toml') (Join-Path $stage 'engine')
foreach ($f in 'README.md', 'README.ru.md', 'CHANGELOG.md', 'LICENSE') {
    if (Test-Path (Join-Path $root $f)) { Copy-Item (Join-Path $root $f) $stage }
}
$zip = Join-Path $root "dist\DwgSketch-v$version.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($file in Get-ChildItem $stage -Recurse -File | Where-Object { $_.FullName -notmatch '__pycache__' }) {
        $entry = $file.FullName.Substring($stage.Length + 1).Replace('\', '/')
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, $entry, [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally { $archive.Dispose() }
Write-Host "Release: $zip"
