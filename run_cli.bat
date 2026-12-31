@echo off
cd /d "%~dp0"
uv run ppt-transcode %*
pause
