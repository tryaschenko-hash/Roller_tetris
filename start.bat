@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Roller Tetris Automation...
python tetris_automation.py
pause
