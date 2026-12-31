# Build the Windows installer (.exe) for 64-bit Windows.
# Needs conda-forge's constructor (e.g. conda create -n constructor_env -c conda-forge constructor) and a Python
# with setuptools, wheel and Pillow for the wheels and the icon. Output and conda cache go outside the synced
# project folder: -Out (default %USERPROFILE%\hierscope-dist).
param(
    [string]$Constructor = "$env:USERPROFILE\miniforge3\envs\constructor_env\Scripts\constructor.exe",
    [string]$Python = "python",
    [string]$Out = "$env:USERPROFILE\hierscope-dist"
)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$root = (Resolve-Path (Join-Path $here "..\..\..")).Path

# 1. the web app inside the plugin is a copy of webapp/hierscope_fpr.html: refresh it
& $Python (Join-Path $root "webapp\build.py")
if ($LASTEXITCODE) { throw "web app build failed" }
Copy-Item (Join-Path $root "webapp\hierscope_fpr.html") (Join-Path $root "apps\napari\src\napari_hierscope\resources\") -Force

# 2. wheels of hierscope and the plugin (no download), and the shortcut icon
$wheels = Join-Path $here "wheels"
if (Test-Path $wheels) { Remove-Item -Recurse -Force $wheels }
New-Item -ItemType Directory $wheels | Out-Null
& $Python -m pip wheel --no-deps --no-build-isolation --no-index -w $wheels $root (Join-Path $root "apps\napari")
if ($LASTEXITCODE) { throw "wheel build failed" }
& $Python -c "import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[2], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])" `
    (Join-Path $root "docs\logo\symbol_512.png") (Join-Path $wheels "hierscope.ico")
if ($LASTEXITCODE) { throw "icon failed" }
# construct.yaml names the wheel files: stop if a version changed without it
$yaml = Get-Content (Join-Path $here "construct.yaml") -Raw
Get-ChildItem $wheels -Filter *.whl | ForEach-Object {
    if ($yaml -notmatch [regex]::Escape($_.Name)) { throw "construct.yaml does not list $($_.Name): update extra_files" }
}

# 3. the installer
New-Item -ItemType Directory -Force $Out | Out-Null
if (-not $env:CONDA_PKGS_DIRS) { $env:CONDA_PKGS_DIRS = Join-Path $Out "pkgs" }
# constructor 3.17 with the rattler solver failed on conda-forge metadata ("malformed version string"); libmamba works
if (-not $env:CONDA_SOLVER) { $env:CONDA_SOLVER = "libmamba" }
# constructor logs to stderr; Windows PowerShell 5.1 would turn each line into an error under "Stop"
$ErrorActionPreference = "Continue"
& $Constructor $here --output-dir $Out 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE) { throw "constructor failed" }
Get-ChildItem $Out -Filter *.exe | Format-Table Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB) } }
