# Short demo (~1-2 min on CPU). Run from the assignment3 folder:  .\demo\run_demo.ps1

Write-Host "`n=== 1) Full LiDAR: M1-M4 on 3 test frames ===" -ForegroundColor Cyan
python demo/demo.py

Write-Host "`n=== 2) Only 10% of LiDAR kept (mini E2) ===" -ForegroundColor Cyan
python demo/demo.py --lidar-keep 0.1

Write-Host "`nFigures are in demo\outputs\" -ForegroundColor Green
