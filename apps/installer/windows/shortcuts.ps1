# Create (or, with -Remove, delete) the Start menu and desktop shortcuts of one hierscope installation.
# The shortcut runs pythonw.exe (no console window) with launch_hierscope.pyw.
param(
    [Parameter(Mandatory = $true)][string]$Prefix,
    [string]$Version = "",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$name = if ($Version) { "hierscope $Version" } else { "hierscope" }
$startMenu = [Environment]::GetFolderPath("Programs")
$desktop = [Environment]::GetFolderPath("Desktop")
$wheels = Join-Path $Prefix "hierscope_wheels"

if ($Remove) {
    # find the shortcuts that point into this installation, whatever their version label
    $shell = New-Object -ComObject WScript.Shell
    foreach ($dir in @($startMenu, $desktop)) {
        Get-ChildItem -Path $dir -Filter "hierscope*.lnk" -ErrorAction SilentlyContinue | ForEach-Object {
            $target = $shell.CreateShortcut($_.FullName).Arguments
            if ($target -like "*$wheels*") { Remove-Item -LiteralPath $_.FullName -Force }
        }
    }
    exit 0
}

$shell = New-Object -ComObject WScript.Shell
foreach ($dir in @($startMenu, $desktop)) {
    if (-not $dir) { continue }
    $lnk = $shell.CreateShortcut((Join-Path $dir "$name.lnk"))
    $lnk.TargetPath = Join-Path $Prefix "pythonw.exe"
    $lnk.Arguments = '"' + (Join-Path $wheels "launch_hierscope.pyw") + '"'
    $lnk.WorkingDirectory = [Environment]::GetFolderPath("UserProfile")
    $lnk.IconLocation = (Join-Path $wheels "hierscope.ico") + ",0"
    $lnk.Description = "hierscope: quantify confocal stacks and compare groups with the animal as the experimental unit"
    $lnk.Save()
}
