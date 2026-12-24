param([ValidateSet('Install','Remove')] [string]$Action = 'Install',
      [string]$Prefix = "$env:LOCALAPPDATA\Programs\memory-aware-rust")
$ErrorActionPreference = 'Stop'
$expected = Get-Content -Raw (Join-Path $PSScriptRoot 'SHA256.json') | ConvertFrom-Json
$state = Join-Path $Prefix 'installed.json'
$prior = $null
if (Test-Path -LiteralPath $state) { $prior = Get-Content -Raw $state | ConvertFrom-Json }
$names = @('memory-aware.exe','gate.exe','proof.exe','acceptance.exe')
foreach ($name in $names) {
    if ((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $name)).Hash -ne $expected.$name) {
        throw "Package validation failed for $name"
    }
    $file = Join-Path $Prefix $name
    if (Test-Path -LiteralPath $file) {
        if (!$prior -or (Get-FileHash -LiteralPath $file).Hash -ne $prior.$name) {
            throw "Refusing to overwrite unrecognized $file"
        }
        $handle = [IO.File]::Open($file,'Open','ReadWrite','None')
        $handle.Dispose()
    }
}
if ($Action -eq 'Remove') {
    foreach ($name in $names) {
        $file = Join-Path $Prefix $name
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
    if ($prior) { Remove-Item -LiteralPath $state }
    Write-Output 'Models, credentials and settings are retained.'
} else {
    New-Item -ItemType Directory -Force $Prefix | Out-Null
    foreach ($name in $names) { Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $Prefix -Force }
    $expected | ConvertTo-Json | Set-Content $state
    Write-Output "Installed under $Prefix"
}
