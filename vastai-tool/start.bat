@echo off
rem Start Vast remote and open it in the browser.
python "%~dp0server.py" %*
if errorlevel 1 pause
