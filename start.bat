@echo off
for /f "usebackq delims=" %%i in ("run.txt") do %%i
pause