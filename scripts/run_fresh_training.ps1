param(
    [ValidateSet(1000000, 2000000, 3000000)]
    [int]$Until = 3000000,
    [ValidateSet('A', 'B', 'C', 'D', 'E', 'F')]
    [string]$Arm,
    [ValidateSet('B', 'C', 'D', 'E')]
    [string]$Control,
    [switch]$RecoverFailed,
    [switch]$Plan
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$queueArguments = @('-B', '-m', 'scripts.fresh_training_queue', '--until', $Until)
if ($Arm) { $queueArguments += @('--arm', $Arm) }
if ($Control) { $queueArguments += @('--control', $Control) }
if ($RecoverFailed) { $queueArguments += '--recover-failed' }
if ($Plan) { $queueArguments += '--plan' }

Push-Location -LiteralPath $root
try {
    & $python @queueArguments
    $queueExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $queueExitCode
