@echo off
REM Opens the Hybrid RAG GUI. Run run.bat once first so packages are installed.
cd /d "%~dp0"
call .venv\Scripts\activate
python src\gui.py
pause
