param([string]$OutputDirectory = 'target/packages')
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
try {
    New-Item -ItemType Directory $work | Out-Null
    New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
    & cargo build --locked --release --bins
    if ($LASTEXITCODE) { throw 'Release build failed' }
    $target = 'target'
    if ($env:CARGO_TARGET_DIR) { $target = $env:CARGO_TARGET_DIR }
    $release = Join-Path $target 'release'
    $version = & (Join-Path $release 'memory-aware.exe') version
    if ($LASTEXITCODE) { throw 'Version check failed' }
    $hostTriple = ((& rustc -vV) | Where-Object { $_.StartsWith('host: ') }).Substring(6)
    $package = "memory-aware-$version-$hostTriple"
    $folder = Join-Path $work $package
    New-Item -ItemType Directory $folder | Out-Null
    foreach ($name in 'memory-aware','proof','gate','acceptance') {
        $file = Join-Path $folder "$name.exe"
        Copy-Item (Join-Path $release "$name.exe") $file
        if ($env:MA_SIGN_THUMBPRINT) {
            $cert = Get-Item "Cert:\CurrentUser\My\$env:MA_SIGN_THUMBPRINT"
            if ((Set-AuthenticodeSignature -FilePath $file -Certificate $cert -HashAlgorithm SHA256).Status -ne 'Valid') {
                throw "Could not sign $name"
            }
        }
    }
    Copy-Item packaging/install.ps1,packaging/check.ps1,README.md,docs/acceptance.md,Cargo.lock $folder
    & cargo tree --locked --prefix none --format '{p} {l}' --edges normal,build --no-dedupe |
        Sort-Object -Unique | Set-Content -Encoding UTF8 (Join-Path $folder 'dependencies.txt')
    if ($LASTEXITCODE) { throw 'Dependency inventory failed' }
    $checksums = @{}
    Get-ChildItem -File $folder | ForEach-Object { $checksums[$_.Name] = (Get-FileHash $_.FullName).Hash }
    $checksums | ConvertTo-Json | Set-Content (Join-Path $folder 'SHA256.json')
    if (!$env:MA_SIGN_THUMBPRINT) { $package += '-UNSIGNED' }
    $archive = Join-Path $OutputDirectory "$package.zip"
    Compress-Archive -Path $folder -DestinationPath $archive -Force
    (Get-FileHash $archive).Hash | Set-Content "$archive.sha256"
    Write-Output $archive
} finally {
    Pop-Location
    if (Test-Path $work) { Remove-Item -Recurse -Force -LiteralPath $work }
}
