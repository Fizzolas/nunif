@echo off

set "IW3_CHUNKER_ORIG_PATH=%PATH%"
call "%~dp0setenv.bat"
python -m iw3.chunker --cli %*
exit /b %ERRORLEVEL%
