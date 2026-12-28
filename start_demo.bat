@echo off
rem Double click: starts the demo and opens it in the browser. Close this window to stop it.
cd /d "%~dp0"
python -m car_llm.demo
if errorlevel 1 echo The demo did not start, see above. If Python or a package is missing: install Python 3.12, then run once: pip install -r requirements.txt (see README.md, "Run it")
pause
