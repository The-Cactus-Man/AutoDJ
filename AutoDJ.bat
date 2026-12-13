@echo off
rem AutoDJ: double-click, or drop tracks/folders on this file
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m autodj.gui %*
