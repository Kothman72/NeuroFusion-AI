<#
.SYNOPSIS
  Creates the ONE shared virtual environment (.venv) for every NeuroFusion AI subsystem.
.EXAMPLE
  .\setup_env.ps1            # install from requirements.txt
  .\setup_env.ps1 -Locked    # install the exact versions from requirements.lock.txt
#>
param([switch]$Locked)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# TensorFlow needs a 64-bit (x64) Python 3.13; the "py" launcher picks it even on ARM64 Windows.
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.13 -m venv .venv
}
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
$requirements = if ($Locked) { "requirements.lock.txt" } else { "requirements.txt" }
& $python -m pip install -r $requirements
& $python -m pip check
& $python -m neurofusion.selfcheck
