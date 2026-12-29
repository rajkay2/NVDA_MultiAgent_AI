$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
foreach ($relative in Get-Content -LiteralPath (Join-Path $root 'config/directories.txt')) {
    if ($relative -notmatch '^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*$') {
        throw "Invalid project directory $relative"
    }
    [void][System.IO.Directory]::CreateDirectory((Join-Path $root $relative))
}
