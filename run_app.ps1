<#
.SYNOPSIS
  Starts NeuroFusion AI using the shared virtual environment.
#>
param([int]$Port = 8501)

Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Error "Virtual environment missing. Run .\setup_env.ps1 first."
    exit 1
}
# Run through "python -m" so it also works where launching streamlit.exe directly is blocked.
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.port $Port
