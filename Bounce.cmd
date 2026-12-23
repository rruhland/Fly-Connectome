@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "MUJOCO_GL=glfw"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYTHONUTF8=1"
"..\SO-101-Sandbox\.venv\Scripts\python.exe" -m scripts.bouncing.console %*
if errorlevel 1 pause
