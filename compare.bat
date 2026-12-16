@echo off
rem Drop one video or image on this file. Double-click it for the webcam.
rem Shows our synthetic-trained models and the open-source detectors side by side (see compare.py).
set SRC=%*
if "%~1"=="" set SRC=webcam
"%~dp0.venv\Scripts\python.exe" -I "%~dp0compare.py" %SRC%
pause
