@echo off
rem Configure and build programmersRAG with MSVC + Ninja.
rem Usage: scripts\build.bat [preset] [extra cmake --build args]
rem Presets: release (default), debug, core (no llama.cpp, fast unit-test build)
setlocal
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=release"
if not "%~1"=="" shift
set "BUILD_ARGS="

:collect_args
if "%~1"=="" goto build
set "BUILD_ARGS=%BUILD_ARGS% %1"
shift
goto collect_args

:build
pushd "%~dp0.." || exit /b 1
call "%~dp0msvc.bat" cmake --preset "%PRESET%"
if errorlevel 1 goto finish
call "%~dp0msvc.bat" cmake --build --preset "%PRESET%" %BUILD_ARGS%
:finish
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
