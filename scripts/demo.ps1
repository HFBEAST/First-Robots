param(
    [string]$Python = $(if ($env:VIRTUAL_ENV) { Join-Path $env:VIRTUAL_ENV 'Scripts/python.exe' } else { 'python' }),
    [switch]$Astra,
    [switch]$NoBrowser,
    [int]$Port = 8765
)
$previous = $env:PYTHONPATH
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $env:PYTHONPATH = (Join-Path (Get-Location) 'src')
    $options = @('-B', '-X', 'utf8', '-m', 'first_robots.mug_demo', '--reuse', '--port', $Port)
    if ($Astra) { $options += '--astra' }
    if ($NoBrowser) { $options += '--no-browser' }
    & $Python @options
    exit $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $previous
    Pop-Location
}
