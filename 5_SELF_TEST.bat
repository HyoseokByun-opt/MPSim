@echo off
REM  Proves the engine on this PC against problems whose answers are known.
REM  About an hour and a half on a laptop. Add --quick for the short set (about 12 minutes).
call "%~dp0_common.bat" || (pause & exit /b 1)
%MPY% "%~dp0app\selftest.py" %*
pause
