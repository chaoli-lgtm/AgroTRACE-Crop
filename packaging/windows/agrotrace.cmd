@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
"%~dp0runtime\python.exe" -B -X utf8 -m agrotrace_crop %*
exit /b %errorlevel%

