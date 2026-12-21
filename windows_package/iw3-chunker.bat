@echo off

set "IW3_CHUNKER_ORIG_PATH=%PATH%"
call "%~dp0setenv.bat"
pushd "%NUNIF_DIR%" && start "" pythonw -m iw3.chunker %* && popd
exit /b 0
