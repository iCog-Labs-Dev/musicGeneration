# Paths are JSON data encoded as UTF-8/base64, never interpolated PowerShell code.
# CreateProcessWithLogonW limits its command line to 1,024 characters, so the
# alternate-credential argv stays fixed while the data lives in private files.
function Write-NewFile([string]$Path, [byte[]]$Bytes) {
    $Stream = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $Stream.Write($Bytes, 0, $Bytes.Length)
        $Stream.Flush($true)
    } finally { $Stream.Dispose() }
}

function New-AudioStandardUserLaunch([string]$Directory, [string]$Script, [string]$Python,
                                     [string]$Scratch, [string]$Git) {
    $Json = @{ Script = $Script; Python = $Python; Scratch = $Scratch; Git = $Git } | ConvertTo-Json -Compress
    $Payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Json))
    $PayloadPath = Join-Path $Directory 'standard-user-payload.b64'
    $LauncherPath = Join-Path $Directory 'standard-user-launch.ps1'
    $Code = @'
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
try {
    $Payload = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'standard-user-payload.b64'), [Text.Encoding]::ASCII)
    $Spec = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Payload)) | ConvertFrom-Json
    $env:TEMP = $Spec.Scratch
    $env:TMP = $Spec.Scratch
    $env:RUNNER_TEMP = $Spec.Scratch
    $env:PATH = [IO.Path]::GetDirectoryName($Spec.Git) + ';' + $env:PATH
    # PS5 command discovery treats [] as wildcards; pwsh treats paths literally.
    $Command = if ($PSVersionTable.PSVersion.Major -le 5) {
        Get-Command -Name ([WildcardPattern]::Escape($Spec.Script)) -ErrorAction Stop
    } else { $Spec.Script }
    & $Command -Python $Spec.Python -ScratchParent $Spec.Scratch
    if (-not $?) { exit 1 }
    exit 0
} catch {
    Write-Error $_
    exit 1
}
'@
    Write-NewFile -Path $PayloadPath -Bytes ([Text.Encoding]::ASCII.GetBytes($Payload))
    try {
        Write-NewFile -Path $LauncherPath -Bytes ([Text.UTF8Encoding]::new($true).GetBytes($Code))
    } catch {
        Remove-Item -LiteralPath $PayloadPath -Force -ErrorAction SilentlyContinue
        throw
    }
    [pscustomobject]@{
        File = $LauncherPath
        ArgumentList = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\standard-user-launch.ps1'
    }
}
