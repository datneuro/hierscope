@echo off
rem Runs after the conda packages are installed in %PREFIX% (e.g. %LOCALAPPDATA%\hierscope-0.1.8).
setlocal
set "W=%PREFIX%\hierscope_wheels"

rem hierscope and the napari plugin, from the bundled wheels (no download)
for %%F in ("%W%\*.whl") do (
  "%PREFIX%\python.exe" -m pip install --no-deps --no-index --no-cache-dir --disable-pip-version-check "%%~fF"
  if errorlevel 1 exit /b 1
)

rem licence files of all components, collected while the extracted packages are still in %PREFIX%\pkgs
"%PREFIX%\python.exe" "%W%\collect_licenses.py" "%PREFIX%"
if errorlevel 1 echo warning: licences not collected

rem Start menu and desktop shortcuts that open napari with the hierscope panels
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%W%\shortcuts.ps1" -Prefix "%PREFIX%" -Version "%INSTALLER_VER%"
if errorlevel 1 echo warning: shortcuts not created
exit /b 0
