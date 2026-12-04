@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion

set "WSL_UTF8=1"
if not defined VF_WIN_HTTP_PROXY (
    if defined http_proxy set "VF_WIN_HTTP_PROXY=%http_proxy%"
)
if not defined VF_WIN_HTTP_PROXY (
    if defined HTTP_PROXY set "VF_WIN_HTTP_PROXY=%HTTP_PROXY%"
)
if not defined VF_WIN_HTTPS_PROXY (
    if defined https_proxy set "VF_WIN_HTTPS_PROXY=%https_proxy%"
)
if not defined VF_WIN_HTTPS_PROXY (
    if defined HTTPS_PROXY set "VF_WIN_HTTPS_PROXY=%HTTPS_PROXY%"
)
if defined WSLENV (
    set "WSLENV=%WSLENV%:VF_WIN_HTTP_PROXY/u:VF_WIN_HTTPS_PROXY/u"
) else (
    set "WSLENV=VF_WIN_HTTP_PROXY/u:VF_WIN_HTTPS_PROXY/u"
)
set "WIN_DIR=%~dp0"
if "!WIN_DIR:~-1!"=="\" set "WIN_DIR=!WIN_DIR:~0,-1!"
pushd "%~dp0" >nul 2>&1

echo ==================================================
echo  VisuForge Voice Fusion Lab — 全功能炼金工作台
echo ==================================================

where wsl.exe >nul 2>&1
if errorlevel 1 goto :err_no_wsl

set "WSL_DISTRO_ARG="
wsl.exe -e bash -c "exit 0" >nul 2>&1
if not errorlevel 1 goto :distro_ready

for %%D in (Ubuntu Ubuntu-24.04 Ubuntu-22.04 Ubuntu-20.04 Debian) do (
    if not defined WSL_DISTRO_ARG (
        wsl.exe -d %%D -e bash -c "exit 0" >nul 2>&1
        if not errorlevel 1 set "WSL_DISTRO_ARG=-d %%D"
    )
)
if not defined WSL_DISTRO_ARG goto :err_no_distro

:distro_ready
set "WSL_DIR="
for /f "usebackq delims=" %%i in (`wsl.exe !WSL_DISTRO_ARG! wslpath -u "!WIN_DIR!" 2^>nul`) do (
    set "WSL_DIR=%%i"
)
if not defined WSL_DIR goto :err_wslpath

echo [信息] 当前目录 [WSL2]: !WSL_DIR!
echo [信息] 正在调用 WSL2 自动完成环境检查、模型校验与工作台启动...
echo.

wsl.exe !WSL_DISTRO_ARG! --cd "!WIN_DIR!" bash ./setup_and_run.sh
set "EXIT_CODE=!ERRORLEVEL!"
if not "!EXIT_CODE!"=="0" goto :err_launch

popd >nul 2>&1
exit /b 0

:err_no_wsl
echo [错误] 未检测到 WSL2 [wsl.exe]。
echo 请先在管理员 PowerShell 中运行以下命令安装 WSL2 与 Ubuntu：
echo   wsl --install -d Ubuntu
echo 安装并重启后再次双击本脚本即可自动完成配置与启动。
popd >nul 2>&1
pause
exit /b 1

:err_no_distro
echo [错误] 检测到 WSL2，但未找到可用的 Ubuntu / Linux 发行版。
echo 请先在管理员 PowerShell 中运行以下命令初始化 Ubuntu，并设置默认用户名与密码：
echo   wsl --install -d Ubuntu
echo 完成后再次双击本脚本即可。
popd >nul 2>&1
pause
exit /b 1

:err_wslpath
echo [错误] 无法将当前目录转换为 WSL2 路径: "!WIN_DIR!"
echo 请确认已在 WSL2 中至少初始化过一次默认 Linux 发行版（如 Ubuntu）。
echo 可在终端运行 wsl --list --verbose 检查发行版状态。
popd >nul 2>&1
pause
exit /b 1

:err_launch
echo.
echo ==================================================
echo [异常退出] 服务未能正常启动或已中断 [退出码: !EXIT_CODE!]
echo 常见排查建议：
echo   1. 确认 WSL2 Ubuntu 中已安装 python3 [^>=3.10] 且网络连接正常；
echo   2. 若端口 7860 被占用，可先关闭旧进程后再重试；
echo   3. 可打开 WSL 终端进入 !WSL_DIR! 手动执行 ./setup_and_run.sh 查看详细日志。
echo ==================================================
popd >nul 2>&1
pause
exit /b !EXIT_CODE!
