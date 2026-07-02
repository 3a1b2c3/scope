@echo off
REM Open the live MemFlow stream in VLC (run AFTER run_memflow_stream.bat is streaming).
REM In a .bat (cmd) you do NOT need the PowerShell "&" call operator.
start "" "C:\Program Files\VideoLAN\VLC\vlc.exe" udp://@127.0.0.1:9000
