@echo off
rem Masaustune Tilvar kisayolu olusturur. Var olan kisayollara dokunmaz.
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -Command "$m=[Environment]::GetFolderPath('Desktop'); $y=Join-Path $m 'Tilvar.lnk'; if (Test-Path -LiteralPath $y) { Write-Host 'Masaustunde Tilvar.lnk zaten var.' } else { $w=New-Object -ComObject WScript.Shell; $s=$w.CreateShortcut($y); $s.TargetPath=(Join-Path (Get-Location) 'Tilvar.bat'); $s.WorkingDirectory=(Get-Location).Path; $s.IconLocation=($env:SystemRoot + '\System32\imageres.dll,109'); $s.Description='Tilvar v1 sohbet'; $s.Save(); Write-Host ('Kisayol olusturuldu: ' + $y) }"
pause
