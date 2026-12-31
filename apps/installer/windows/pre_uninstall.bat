@echo off
rem Runs before the uninstaller removes %PREFIX%: remove the shortcuts that post_install.bat created.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%PREFIX%\hierscope_wheels\shortcuts.ps1" -Prefix "%PREFIX%" -Remove
exit /b 0
