@echo off
rem Hapus semua rapat hasil unggahan demo sehingga database kembali ke 14 rapat bawaan.
rem Rapat bawaan (outputs\mongo_export\meetings.json) tidak disentuh. API tidak perlu dimatikan.
setlocal
cd /d "%~dp0"
sc query MongoDB | findstr /c:"RUNNING" >nul
if not errorlevel 1 goto :jalan
echo Menyalakan MongoDB. Jendela UAC akan muncul: klik Yes.
call scripts\mongo-nyala.cmd
:jalan
.venv\Scripts\python.exe scripts\demo_reset.py %*
pause
