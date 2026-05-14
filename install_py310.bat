@echo off
chcp 65001 >nul
title 安装 Python 3.10 到 F盘

echo ========================================
echo     🐍 安装 Python 3.10 到 F盘
echo ========================================
echo.

:: 创建安装目录
mkdir "F:\Python310" 2>nul

:: 下载 Python 3.10.11 安装包
set PYTHON_INSTALLER=F:\Python310\python-3.10.11-amd64.exe
set DOWNLOAD_URL=https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe

if not exist "%PYTHON_INSTALLER%" (
    echo 📥 下载 Python 3.10.11...
    echo    来源: %DOWNLOAD_URL%
    powershell -Command "& {Invoke-WebRequest -Uri '%DOWNLOAD_URL%' -OutFile '%PYTHON_INSTALLER%'}"
    
    if not exist "%PYTHON_INSTALLER%" (
        echo ❌ 下载失败，请手动下载：
        echo    %DOWNLOAD_URL%
        echo    保存到: %PYTHON_INSTALLER%
        pause
        exit /b 1
    )
    echo ✅ 下载完成
) else (
    echo ✅ 安装包已存在
)

:: 静默安装到F盘
echo 🔧 安装到 F:\Python310...
"%PYTHON_INSTALLER%" /quiet InstallAllUsers=0 TargetDir=F:\Python310 AssociateFiles=0 PrependPath=0

:: 等待安装完成
timeout /t 5 /nobreak >nul

:: 验证安装
if exist "F:\Python310\python.exe" (
    echo ✅ Python 3.10 安装成功！
    F:\Python310\python.exe --version
) else (
    echo ❌ 安装失败
    pause
    exit /b 1
)

:: 创建快捷命令
echo @echo off > F:\Python310\python310.bat
echo F:\Python310\python.exe %%* >> F:\Python310\python310.bat

echo.
echo ========================================
echo ✅ 安装完成！
echo    路径: F:\Python310\python.exe
echo    版本: 
F:\Python310\python.exe --version
echo.
echo 按任意键退出...
pause
