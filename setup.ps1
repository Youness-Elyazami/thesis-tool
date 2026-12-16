# First run on Windows: install uv if missing, build .venv, add the desktop
# shortcut and start STAT. Safe to run again.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# Where uv's installer puts it; an open session may not list that folder yet.
$env:Path = "$env:Path;$env:USERPROFILE\.local\bin"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv could not be installed; see https://docs.astral.sh/uv/"
}

uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# WordNet and the name list ship with STAT; this only refetches a missing bundle.
uv run python -c "from thesis_tool.profiler import download_corpora; download_corpora()"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run python scripts/install_desktop_entry.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# stat-gui has no console, so this window can close while STAT runs.
Start-Process -FilePath "$PSScriptRoot\.venv\Scripts\stat-gui.exe" -WorkingDirectory $PSScriptRoot
