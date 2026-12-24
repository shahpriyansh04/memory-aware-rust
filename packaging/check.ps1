param([string]$Previous)
$ErrorActionPreference = 'Stop'
$trial = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$old = $env:LOCALAPPDATA
try {
    $env:LOCALAPPDATA = $trial
    $prefix = Join-Path $trial 'Programs\memory-aware-rust'
    $models = Join-Path $trial 'memory-aware\models'
    New-Item -ItemType Directory $models | Out-Null
    Set-Content (Join-Path $models 'marker') 'preserve'
    if ($Previous) { & (Join-Path $Previous 'install.ps1') }
    & (Join-Path $PSScriptRoot 'install.ps1')
    & (Join-Path $prefix 'acceptance.exe') --quick --out (Join-Path $trial 'check') --parts g2_service memory
    if ($LASTEXITCODE) { throw 'Service check failed' }
    & (Join-Path $PSScriptRoot 'install.ps1') -Action Remove
    if ((Test-Path (Join-Path $prefix 'memory-aware.exe')) -or
        (Get-Content (Join-Path $models 'marker')) -ne 'preserve') { throw 'Removal check failed' }
    Write-Output 'Isolated service and package lifecycle passed'
} finally {
    $env:LOCALAPPDATA = $old
    if (Test-Path $trial) { Remove-Item -Recurse -Force -LiteralPath $trial }
}
