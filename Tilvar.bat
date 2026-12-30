@echo off
rem Tilvar v1 - tek tikla baslatici (yerel, http://127.0.0.1:7860)
rem Resmi model: checkpoints\sft\best.pt    CUDA varsa GPU, yoksa CPU (otomatik)
rem Sunucu hazir olunca (/api/bilgi yanit verince) tarayici acilir.
rem Bu pencere kapaninca sunucu da kapanir. Kapatmak icin pencereyi kapat ya da Ctrl+C.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
if "%TILVAR_PORT%"=="" set TILVAR_PORT=7860
set TILVAR_SIFRE=
title Tilvar v1

set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
  echo [HATA] Python ortami bulunamadi: %CD%\.venv
  echo Once kur.bat dosyasini calistirip kurulumu tamamlayin.
  pause
  exit /b 1
)
if not exist "checkpoints\sft\best.pt" (
  echo [HATA] Resmi model bulunamadi: %CD%\checkpoints\sft\best.pt
  pause
  exit /b 1
)

"%PY%" scripts\tilvar_port_kontrol.py %TILVAR_PORT%
if errorlevel 11 goto dolu
if errorlevel 10 goto calisiyor

echo Tilvar baslatiliyor, port %TILVAR_PORT%. Model yuklenince tarayici kendiliginden acilacak.
echo Kapatmak icin bu pencereyi kapatin.
rem Bekleyici bu cmd surecini izler; pencere kapanirsa tarayici acmadan cikar
for /f %%p in ('powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter ('ProcessId=' + $PID)).ParentProcessId"') do set CMD_PID=%%p
start "" /b "%PY%" scripts\tilvar_tarayici_bekle.py %TILVAR_PORT% %CMD_PID%
"%PY%" tilvar_sunucu.py --ckpt checkpoints/sft/best.pt --device auto --port %TILVAR_PORT%
echo.
echo Tilvar sunucusu kapandi.
pause
exit /b 0

:calisiyor
echo Tilvar zaten calisiyor, port %TILVAR_PORT%. Mevcut sunucuya baglaniliyor, tarayici aciliyor.
start "" http://127.0.0.1:%TILVAR_PORT%
exit /b 0

:dolu
echo [HATA] %TILVAR_PORT% portu baska bir program tarafindan kullaniliyor; Tilvar baslatilmadi.
echo O programi kapatin ya da baska bir port kullanin. Ornek: set TILVAR_PORT=7861 sonra Tilvar.bat
pause
exit /b 1
