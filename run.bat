@echo off
REM One-click setup and run for Windows. Double-click this file.
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
echo Installing requirements (first time takes a few minutes)...
pip install -r requirements.txt
echo.
echo Running demo...
python src\hybrid_rag.py --demo
echo.
pause
