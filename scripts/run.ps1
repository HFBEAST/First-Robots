$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot 'src'
$previousPythonPath = $env:PYTHONPATH

try {
    $env:PYTHONPATH = if ($previousPythonPath) {
        "$sourceRoot;$previousPythonPath"
    } else {
        $sourceRoot
    }
    $python = if ($env:VIRTUAL_ENV) { Join-Path $env:VIRTUAL_ENV 'Scripts/python.exe' } else { 'py' }
    $options = if ($env:VIRTUAL_ENV) { @('-X', 'utf8') } else { @('-3', '-X', 'utf8') }
    if ($MyInvocation.ExpectingInput) {
        $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
        $input | & $python @options -m first_robots.cli @args
    } else {
        & $python @options -m first_robots.cli @args
    }
    exit $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $previousPythonPath
}
