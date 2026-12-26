@echo off
cd /d "%~dp0"
if not exist C:\inkenv\Scripts\python.exe py -3 -m venv C:\inkenv || exit /b 1
if not exist model\weights.bin (
  C:\inkenv\Scripts\python -m pip install --upgrade pip numpy pillow || exit /b 1
  C:\inkenv\Scripts\python train_model.py || exit /b 1
)
start http://localhost:8000
C:\inkenv\Scripts\python -m http.server 8000
