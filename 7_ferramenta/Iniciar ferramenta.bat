@echo off
rem ============================================================================
rem  Contagem de núcleos (citologia oral): abre a ferramenta no navegador.
rem
rem  Duplo clique neste arquivo (ou num atalho dele na Área de Trabalho).
rem  Se a ferramenta já estiver aberta, só traz o navegador.
rem
rem  O Python usado é o caminho escrito em python_local.txt, nesta pasta (uma linha,
rem  por exemplo C:\miniconda3\envs\cellvit\python.exe; "where python" no Anaconda
rem  Prompt, com o ambiente ativado, mostra o caminho). Sem esse arquivo, usa o
rem  "python" do PATH. O python_local.txt fica fora do git.
rem ============================================================================
set "PYTHON="
if exist "%~dp0python_local.txt" set /p PYTHON=<"%~dp0python_local.txt"
if not defined PYTHON set "PYTHON=python"
set "PORTA=8765"

chcp 65001 >nul
title Contagem de núcleos — não feche esta janela durante uma análise
cd /d "%~dp0"

"%PYTHON%" --version >nul 2>&1
if errorlevel 1 (
  echo.
  echo  Não encontrei o Python:
  echo    %PYTHON%
  echo  Escreva o caminho do python.exe do ambiente em python_local.txt, nesta pasta.
  echo.
  pause
  exit /b 1
)

rem avisos técnicos (em inglês) não interessam a quem usa a ferramenta
set "PYTHONWARNINGS=ignore"
set "PYTHONIOENCODING=utf-8"
set "WANDB_SILENT=true"
set "TF_CPP_MIN_LOG_LEVEL=3"

rem a ferramenta cria este arquivo quando consegue abrir; assim dá para separar
rem "não abriu" de "foi encerrada depois de aberta"
set "FERRAMENTA_MARCA=%TEMP%\contagem_nucleos_%RANDOM%%RANDOM%.aberta"
if exist "%FERRAMENTA_MARCA%" del "%FERRAMENTA_MARCA%"

"%PYTHON%" -m ferramenta.app --porta %PORTA% %*
set "CODIGO=%errorlevel%"
set "ABRIU=0"
if exist "%FERRAMENTA_MARCA%" (
  set "ABRIU=1"
  del "%FERRAMENTA_MARCA%"
)
if "%CODIGO%"=="0" exit /b 0
echo.
if "%ABRIU%"=="1" (
  echo  A ferramenta foi encerrada. Para usá-la de novo, abra o atalho "Contagem de núcleos".
) else (
  echo  A ferramenta não pôde ser aberta. Veja a mensagem acima.
)
pause
