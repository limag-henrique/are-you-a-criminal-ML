@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Compilador LaTeX - Weizenbaum Conference 2027

cd /d "%~dp0"

REM Localiza Python com PyMuPDF/pypdf (preferindo Python 3.14 global)
set "PY_EXE="
if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
if not defined PY_EXE (
  where py >nul 2>nul && set "PY_EXE=py"
)
if not defined PY_EXE (
  where python >nul 2>nul && set "PY_EXE=python"
)
if not defined PY_EXE (
  echo [ERRO] Python nao encontrado no sistema.
  pause
  exit /b 1
)

REM Suporte a argumentos de linha de comando (execucao direta sem menu)
if not "%~1"=="" (
  "%PY_EXE%" "%~dp0compile_versions.py" %~1
  goto END_CODE
)

:MENU
cls
echo ========================================================================
echo   WEIZENBAUM CONFERENCE 2027 - COMPILADOR LATEX EM UM CLIQUE
echo ========================================================================
echo   [1] Compilar Short Abstract (max. 250 palavras - PDF + Abstract.txt)
echo   [2] Compilar Extended Abstract Anonimizado (max. 5.500 chars PDF)
echo   [3] Compilar Artigo Completo Unificado (LaTeX + TikZ + Tabelas + Figs)
echo   [4] Compilar TODAS as versoes + Auditoria + ZIP Overleaf
echo   [5] Limpar arquivos temporarios (.build)
echo   [6] Abrir pasta output
echo   [0] Sair
echo ========================================================================
set /p "OPT=Escolha uma opcao [0-6]: "

if "%OPT%"=="1" (
  "%PY_EXE%" "%~dp0compile_versions.py" abstract
  pause
  goto MENU
)
if "%OPT%"=="2" (
  "%PY_EXE%" "%~dp0compile_versions.py" extended
  pause
  goto MENU
)
if "%OPT%"=="3" (
  "%PY_EXE%" "%~dp0compile_versions.py" full
  pause
  goto MENU
)
if "%OPT%"=="4" (
  "%PY_EXE%" "%~dp0compile_versions.py" all
  echo.
  echo Abrindo pasta output...
  start "" "%~dp0output"
  pause
  goto MENU
)
if "%OPT%"=="5" (
  "%PY_EXE%" "%~dp0compile_versions.py" clean
  pause
  goto MENU
)
if "%OPT%"=="6" (
  start "" "%~dp0output"
  goto MENU
)
if "%OPT%"=="0" exit /b 0

echo Opcao invalida.
pause
goto MENU

:END_CODE
exit /b %ERRORLEVEL%
