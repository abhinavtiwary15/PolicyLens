@echo off
setlocal
cd /d "%~dp0"
echo Starting PolicyLens V3 local server at http://127.0.0.1:8000 ...
python backend/server.py
