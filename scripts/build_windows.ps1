#Requires -Version 5.1
<#
.SYNOPSIS
    在 Windows (MSVC) 上一键编译 libriichi 扩展并安装到 mortal\libriichi.pyd
.EXAMPLE
    .\scripts\build_windows.ps1
    .\scripts\build_windows.ps1 -NoMimalloc
#>
param(
    [switch]$NoMimalloc,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

Write-Host "=== 1. 检查构建环境 ===" -ForegroundColor Cyan
$pythonPath = (Get-Command python -ErrorAction Stop).Source
$cargoPath = (Get-Command cargo -ErrorAction Stop).Source
Write-Host "Python: $pythonPath"
Write-Host "Cargo:  $cargoPath"

python -c "import sys, torch, numpy, toml, tensorboard, tqdm; print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
cargo --version
rustc --version

Write-Host "`n=== 2. 编译 libriichi (--release) ===" -ForegroundColor Cyan
$env:PYO3_PYTHON = $pythonPath

if ($NoMimalloc) {
    cargo build -p libriichi --lib --release --no-default-features --features pymod
} else {
    cargo build -p libriichi --lib --release
}

$dllPath = Join-Path $RepoRoot "target\release\riichi.dll"
if (-not (Test-Path $dllPath)) {
    throw "未找到编译产物 $dllPath"
}

$pydPath = Join-Path $RepoRoot "mortal\libriichi.pyd"
Copy-Item -Force $dllPath $pydPath
Write-Host "已安装: $pydPath" -ForegroundColor Green

Write-Host "`n=== 3. 验证 Python 导入 ===" -ForegroundColor Cyan
Push-Location (Join-Path $RepoRoot "mortal")
try {
    python -c "import libriichi; from libriichi.consts import obs_shape, ACTION_SPACE, GRP_SIZE; print('libriichi OK! v4 obs:', obs_shape(4), 'ACTION_SPACE:', ACTION_SPACE, 'GRP_SIZE:', GRP_SIZE)"
} finally {
    Pop-Location
}

if (-not $SkipSmokeTest) {
    Write-Host "`n=== 4. 运行端到端冒烟测试 ===" -ForegroundColor Cyan
    python (Join-Path $RepoRoot "scripts\smoke_test.py")
}
