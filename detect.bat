@echo off
rem Drop images, videos or a folder on this file. Double-click it for the webcam.
set SRC=%*
if "%~1"=="" set SRC=webcam
"%~dp0.venv\Scripts\python.exe" "%~dp0detect.py" %SRC%
pause
