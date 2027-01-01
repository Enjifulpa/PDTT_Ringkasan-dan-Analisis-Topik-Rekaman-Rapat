@echo off
rem Demo satu klik: nyalakan MongoDB, jalankan API (dengan pemanasan model), lalu buka http://localhost:8000/app/
rem Tidak butuh internet: model Whisper & halaman web dibaca dari disk. Tutup jendela "API Notulen" untuk mematikan API.
setlocal
cd /d "%~dp0"
title Demo Notulen Rapat
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto :tanpa_venv

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PEMANASAN=1

echo [1/4] MongoDB
sc query MongoDB | findstr /c:"RUNNING" >nul
if not errorlevel 1 goto :mongo_ok
echo       Menyalakan MongoDB. Jendela UAC akan muncul: klik Yes.
call scripts\mongo-nyala.cmd
sc query MongoDB | findstr /c:"RUNNING" >nul
if errorlevel 1 goto :mongo_gagal
:mongo_ok
echo       MongoDB menyala.

echo [2/4] API FastAPI di port 8000
powershell -NoProfile -Command "try { Invoke-RestMethod http://localhost:8000/kesiapan -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 goto :api_sudah
start "API Notulen - tutup jendela ini untuk mematikan API" cmd /k %PY% -m uvicorn api.main:app --port 8000
echo       API dijalankan di jendela baru.
goto :tunggu
:api_sudah
echo       API sudah berjalan.

:tunggu
echo [3/4] Pemanasan model: Whisper small, classifier, model topik. Tunggu sampai siap...
powershell -NoProfile -Command "$t0 = Get-Date; while (((Get-Date) - $t0).TotalSeconds -lt 240) { try { $r = Invoke-RestMethod http://localhost:8000/kesiapan -TimeoutSec 3; $s = $r.pemanasan.status; if ($s -eq 'siap') { Write-Host ('      Model siap, pemanasan {0} detik.' -f $r.pemanasan.detik); exit 0 }; if ($s -eq 'gagal' -or $s -eq 'mati') { Write-Host ('      Status pemanasan: ' + $s); exit 2 } } catch {}; Start-Sleep -Seconds 2 }; exit 1"
if errorlevel 2 echo       PERINGATAN: pemanasan tidak selesai. Unggahan pertama akan lebih lama; lihat jendela API.
if errorlevel 1 if not errorlevel 2 echo       PERINGATAN: API belum menjawab setelah 4 menit. Periksa jendela "API Notulen".

echo [4/4] Membuka http://localhost:8000/app/
start "" http://localhost:8000/app/
echo.
echo Siap untuk demo. Setelah selesai: demo_reset.bat mengembalikan database ke 14 rapat.
powershell -NoProfile -Command "Start-Sleep -Seconds 8"
exit /b 0

:tanpa_venv
echo [GAGAL] .venv tidak ditemukan. Ikuti langkah Setup di README terlebih dahulu.
pause
exit /b 1

:mongo_gagal
echo [GAGAL] MongoDB belum menyala. Coba jalankan scripts\mongo-nyala lalu ulangi.
pause
exit /b 1
