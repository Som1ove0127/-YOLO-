# Exercise the installer's file operations with a tiny isolated payload.
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
$root = Join-Path $project ('outputs\installer-check-' + [guid]::NewGuid().ToString('N'))
$source = Join-Path $root 'payload'
$target = Join-Path $root 'test-install'
New-Item -ItemType Directory -Path (Join-Path $source 'runtime'),$target | Out-Null
$manifest = Join-Path $root 'manifest.txt'
$items = @('desktop.pyw', 'runtime\pythonw.exe')
Set-Content -LiteralPath $manifest -Value $items -Encoding UTF8
foreach ($item in $items) { Set-Content -LiteralPath (Join-Path $source $item) -Value 'test' }
$kept = Join-Path $target 'unlisted.db'
Set-Content -LiteralPath $kept -Value 'preserve'
$assembly = Join-Path $root 'fixture.exe'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $compiler /nologo /codepage:65001 /target:winexe /define:SETUP /reference:System.Windows.Forms.dll "/resource:$manifest,payload" "/out:$assembly" (Join-Path $project 'desktop\Launcher.cs')
if ($LASTEXITCODE) { throw 'Compile failed' }
$type = [Reflection.Assembly]::LoadFile($assembly).GetType('Launcher')
$payload = $type.GetMethod('Payload', [Reflection.BindingFlags]'NonPublic,Static')
$payload.Invoke($null, @($source.ToString(), $target.ToString(), $false))
foreach ($item in $items) {
    if (-not (Test-Path -LiteralPath (Join-Path $target $item))) { throw "Missing $item" }
}
$payload.Invoke($null, @($source.ToString(), $target.ToString(), $true))
if ((Get-Content -LiteralPath $kept) -ne 'preserve') { throw 'Unexpected data change' }
if ((Get-ChildItem -LiteralPath $target).Count -ne 1) { throw 'Program files remain' }
Write-Output 'PASS isolated install/remove, unlisted database retained'
