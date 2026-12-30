@echo off
rem Tilvar kurulumu: mevcut .venv'e dayanmadan yeni bir sanal ortam kurar.
rem   kur.bat          CUDA mi CPU mu diye sorar
rem   kur.bat cuda     NVIDIA GPU icin CUDA 12.8 PyTorch
rem   kur.bat cpu      yalniz CPU PyTorch
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

set SECIM=%~1
if /i "%SECIM%"=="cuda" goto secildi
if /i "%SECIM%"=="cpu" goto secildi
echo.
echo PyTorch hangi surumle kurulsun?
echo   1^) CUDA - NVIDIA ekran karti var, onerilir ve daha hizli
echo   2^) CPU  - ekran karti yok ya da yalniz islemci
choice /c 12 /n /m "Seciminiz (1/2): "
if errorlevel 2 (set SECIM=cpu) else (set SECIM=cuda)
:secildi

rem Python 3.10-3.13 ara: once py baslatici, sonra python
set PYEXE=
where py >nul 2>&1 && set PYEXE=py -3
if not defined PYEXE (
  where python >nul 2>&1 && set PYEXE=python
)
if not defined PYEXE (
  echo [HATA] Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10-3.13 kurun
  echo ve kurulumda "Add python.exe to PATH" secenegini isaretleyin.
  pause
  exit /b 1
)
%PYEXE% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
if errorlevel 1 (
  echo [HATA] Python 3.10-3.13 gerekli. Bulunan surum:
  %PYEXE% --version
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" (
  echo .venv zaten var, yeniden kullanilacak.
) else (
  echo Sanal ortam olusturuluyor...
  %PYEXE% -m venv .venv
  if errorlevel 1 goto hata
)
set VPY=.venv\Scripts\python.exe
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto hata

if /i "%SECIM%"=="cuda" (
  echo CUDA 12.8 PyTorch kuruluyor...
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
) else (
  echo CPU PyTorch kuruluyor...
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
)
if errorlevel 1 goto hata

"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto hata

echo.
echo Denetim:
"%VPY%" -c "import torch, tokenizers; print('torch', torch.__version__, '| CUDA kullanilabilir:', torch.cuda.is_available(), '| tokenizers', tokenizers.__version__)"
if errorlevel 1 goto hata
echo.
echo Kurulum tamam. Baslatmak icin Tilvar.bat dosyasina cift tiklayin.
pause
exit /b 0

:hata
echo.
echo [HATA] Kurulum tamamlanamadi. Yukaridaki mesaji kontrol edin. Internet baglantisi gerekir.
pause
exit /b 1
