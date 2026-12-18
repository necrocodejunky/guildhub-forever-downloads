# Windows setup (PowerShell). Run from the parking-stall-mapper folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1            # core only
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Vision    # + YOLO (CPU torch)
param([switch]$Vision)
$ErrorActionPreference = "Stop"

$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($py) { py -3.11 -m venv .venv } else { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip wheel
# rasterio / pyogrio / pyproj ship Windows wheels with GDAL & PROJ bundled: no OSGeo4W needed.
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($Vision) {
    & .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    & .\.venv\Scripts\python.exe -m pip install ultralytics
}
& .\.venv\Scripts\python.exe -m pytest -q
Write-Host ""
Write-Host "Ready. Try:  .\.venv\Scripts\python.exe build_lot.py --demo --serve"
