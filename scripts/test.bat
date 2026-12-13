@echo off
rem Build and run the C++ and frontend tests without downloading models.
rem Usage: scripts\test.bat [preset] [extra ctest args]
rem Presets: core (default, no llama.cpp), release, debug
setlocal
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=core"
if not "%~1"=="" shift
set "TEST_ARGS="

:collect_args
if "%~1"=="" goto test
set "TEST_ARGS=%TEST_ARGS% %1"
shift
goto collect_args

:test
where node >nul 2>&1
if errorlevel 1 (
  echo error: Node.js is required for the frontend tests. Install Node.js 22 or newer.
  exit /b 1
)
pushd "%~dp0.." || exit /b 1
call "%~dp0build.bat" "%PRESET%"
if errorlevel 1 goto finish
call "%~dp0msvc.bat" ctest --preset "%PRESET%" %TEST_ARGS%
if errorlevel 1 goto finish
node frontend/dev/test.js
:finish
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
