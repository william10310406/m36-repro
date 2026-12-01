@echo off
rem Double-click: prepare data and open the notebook in Jupyter Lab.
rem Messages are in Chinese; see tools\windows_launcher.ps1
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows_launcher.ps1" -Mode lab
pause
