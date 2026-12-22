@echo off
rem Mematikan layanan MongoDB. Butuh hak admin: jendela UAC akan muncul.
rem Pakai: scripts\mongo-mati
powershell -NoProfile -Command "Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile -Command Stop-Service MongoDB'"
powershell -NoProfile -Command "Get-Service MongoDB | Format-Table Name,Status,StartType -AutoSize"
