@echo off
chcp 65001 > nul

echo Запуск метеостанции...
py -m pip install -r requirements.txt
py app.py

pause