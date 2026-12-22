@echo off
rem Menyalakan layanan MongoDB (start Manual). Butuh hak admin: jendela UAC akan muncul.
rem Pakai: scripts\mongo-nyala
powershell -NoProfile -Command "Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile -Command Start-Service MongoDB'"
powershell -NoProfile -Command "Get-Service MongoDB | Format-Table Name,Status,StartType -AutoSize"
