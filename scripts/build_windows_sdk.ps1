<#
.SYNOPSIS
    Builds `zedskel2_sdk.dll` on Windows x64 against the official Stereolabs ZED SDK
    using Visual Studio 2022 Build Tools (or Visual Studio) and stages the runtime DLL
    into both the repository (`bin\zedskel2_sdk.dll`) and `%LOCALAPPDATA%\zedskel2-runtime\bin`.
#>
[CmdletBinding()]
param(
    [string]$ZedSdkRoot = "",
    [string]$BuildDir = "build",
    [string]$Config = "Release",
    [switch]$StageRuntime,
    [switch]$BuildVisualizer
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $ZedSdkRoot) {
    if ($env:ZED_SDK_ROOT_DIR -and (Test-Path $env:ZED_SDK_ROOT_DIR)) {
        $ZedSdkRoot = $env:ZED_SDK_ROOT_DIR
    } elseif (Test-Path "C:\Program Files (x86)\ZED SDK") {
        $ZedSdkRoot = "C:\Program Files (x86)\ZED SDK"
    } elseif (Test-Path "C:\Program Files\ZED SDK") {
        $ZedSdkRoot = "C:\Program Files\ZED SDK"
    } else {
        throw "Stereolabs ZED SDK not found. Install ZED SDK first or pass -ZedSdkRoot <path>."
    }
}

$ZedSdkRoot = (Resolve-Path $ZedSdkRoot).Path
Write-Host "Using ZED SDK: $ZedSdkRoot"

$cmakeArgs = @(
    "-S", $RepoRoot,
    "-B", (Join-Path $RepoRoot $BuildDir),
    "-G", "Visual Studio 17 2022",
    "-A", "x64",
    "-DCMAKE_PREFIX_PATH=$ZedSdkRoot",
    "-DZS2_BUILD_EXAMPLES=ON",
    "-DZS2_BUILD_TESTS=ON",
    ("-DZS2_BUILD_VISUALIZER=" + ($(if ($BuildVisualizer) { "ON" } else { "OFF" })))
)

& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

& cmake --build (Join-Path $RepoRoot $BuildDir) --config $Config --parallel
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE"
}

$dllPath = Join-Path $RepoRoot "bin\zedskel2_sdk.dll"
if (-not (Test-Path $dllPath)) {
    throw "Expected output DLL missing: $dllPath"
}
Write-Host "Built: $dllPath"

if ($StageRuntime) {
    $stageBin = Join-Path $env:LOCALAPPDATA "zedskel2-runtime\bin"
    New-Item -ItemType Directory -Force -Path $stageBin | Out-Null
    Copy-Item -Force $dllPath (Join-Path $stageBin "zedskel2_sdk.dll")
    Write-Host "Staged runtime DLL to: $stageBin\zedskel2_sdk.dll"
}
