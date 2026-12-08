@echo off
REM Starts NeuroFusion AI with the shared virtual environment.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment missing. Run setup_env.ps1 first.
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py %*
