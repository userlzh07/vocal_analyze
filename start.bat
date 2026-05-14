@echo off
chcp 65001 >nul
title Vocal AI Processor - F Drive Edition

echo ========================================
echo     Vocal AI Processor - F Drive Edition
echo ========================================
echo.

:: ========== 强制所有路径到 F 盘 ==========
set TMP=F:\vocal\temp
set TEMP=F:\vocal\temp
set TMPDIR=F:\vocal\temp
set PIP_CACHE_DIR=F:\vocal\pip_cache
set PYTHONUTF8=1

:: 创建目录
mkdir "F:\vocal\models" 2>nul
mkdir "F:\vocal\input" 2>nul
mkdir "F:\vocal\output" 2>nul
mkdir "F:\vocal\temp" 2>nul
mkdir "F:\vocal\recordings" 2>nul
mkdir "F:\vocal\pip_cache" 2>nul

:: Python 路径（F盘安装）
set PYTHON=F:\Python310\python.exe

if not exist "%PYTHON%" (
    echo ERROR: F:\Python310\python.exe not found
    echo Please run install_python310.bat first
    pause
    exit /b 1
)

echo Python: %PYTHON%
%PYTHON% --version

F:
cd \vocal

:: 创建虚拟环境
if not exist "venv" (
    echo Creating virtual environment...
    %PYTHON% -m venv venv --clear
)

call venv\Scripts\activate.bat

:: 设置镜像
set PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
set PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

:: ========== 智能安装：只在不存在时安装 ==========
echo.
echo Checking dependencies...

:: 检查并安装函数
call :check_install numpy "numpy==1.26.4"
call :check_install scipy "scipy==1.11.4"
call :check_install sklearn "scikit-learn"
call :check_install matplotlib "matplotlib"
call :check_install torch "torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121"
call :check_install librosa "librosa==0.10.1 soundfile sounddevice"
call :check_install demucs "demucs"
call :check_install torchcrepe "torchcrepe"
:: 降级到 3.50.2 避免 TypeError
call :check_install gradio "gradio==3.50.2"

goto :after_install

:check_install
python -c "import %~1" 2>nul
if errorlevel 1 (
    echo Installing %~2 ...
    pip install %~2 --cache-dir "F:\vocal\pip_cache"
) else (
    echo %~1 already installed, skip
)
exit /b

:after_install

:: 只保留简单的存在性检查
call :check_install gradio "gradio==3.50.2"

:: 下载模型（只在不存在时）
echo.
echo Checking AI models...

if not exist "F:\vocal\models\hub\checkpoints\htdemucs_ft.th" (
    if not exist "F:\vocal\models\checkpoints\htdemucs_ft.th" (
        echo Downloading Demucs model...
        python -c "import os; os.environ['TORCH_HOME']='F:/vocal/models'; from demucs.pretrained import get_model; get_model('htdemucs_ft')"
    ) else (
        echo Demucs model already exists
    )
) else (
    echo Demucs model already exists
)

:: 启动前清空临时文件
del /q "F:\vocal\temp\*" 2>nul

echo.
echo ========================================
echo Starting server...
echo Open browser: http://127.0.0.1:7860
echo ========================================
echo.

python web_app.py

pause
