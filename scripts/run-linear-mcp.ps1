# run-linear-mcp.ps1
#
# Local stdio MCP launcher for Linear. Used by opencode.jsonc's
# `mcp.servers.linear` entry (type: "local"). OpenCode spawns this
# script, talks JSON-RPC over stdin/stdout, and the script:
#   1. Reads LINEAR_API_KEY from the project-root .env
#   2. Spawns the vendored Node.js (shipped with codegraph)
#   3. Node runs scripts/linear-mcp-proxy.mjs, a self-contained
#      stdio <-> HTTP proxy that talks to Linear's MCP over HTTPS
#      with the API key in the Authorization header.
#
# Why a wrapper instead of a direct OpenCode local-MCP entry?
# ---------------------------------------------------------------
# OpenCode's `mcp.servers.<name>.environment` block injects env vars
# into the spawned process, but it does NOT auto-load a .env file.
# This script is the smallest thing that bridges .env -> process env.
#
# Why a hand-rolled proxy (linear-mcp-proxy.mjs) instead of `mcp-remote`?
# ---------------------------------------------------------------
# `mcp-remote` ships as an npm package and needs `npx` on PATH. Node.js
# is not installed on this machine (only the vendored copy inside the
# codegraph install), so we can't bootstrap `mcp-remote`. The proxy is
# ~100 lines of stdlib-only Node 18+ (uses built-in fetch + streams),
# zero npm dependencies, and runs on the vendored node.exe directly.
# Generate a new key at https://linear.app/settings/api.

$ErrorActionPreference = 'Stop'

# Resolve the project root (one level up from this script).
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$envFile = Join-Path $projectRoot '.env'

if (-not (Test-Path -LiteralPath $envFile)) {
  throw ".env not found at $envFile. Create it with a line:`n  LINEAR_API_KEY=""lin_api_..."""
}

# Minimal .env parser:
#   - skips blank lines and lines starting with '#'
#   - accepts KEY=value and KEY="value" (strips surrounding double quotes)
Get-Content -LiteralPath $envFile -Raw |
  ForEach-Object { $_ -split "`r?`n" } |
  ForEach-Object {
    $line = $_
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("?)([^"\r\n]*)\2\s*$') {
      [System.Environment]::SetEnvironmentVariable($matches[1], $matches[3], 'Process')
    }
  }

if (-not $env:LINEAR_API_KEY -or $env:LINEAR_API_KEY.Trim() -eq '') {
  throw "LINEAR_API_KEY missing or empty in $envFile. Add a line like:`n  LINEAR_API_KEY=""lin_api_..."""
}

# Vendored Node.js shipped with codegraph. Bypasses PATH lookup.
# Path matches the one anchored in opencode.jsonc for the codegraph entry;
# if codegraph is ever reinstalled to a different location, update both.
$nodeExe = "$env:LOCALAPPDATA\codegraph\current\node.exe"
if (-not (Test-Path -LiteralPath $nodeExe)) {
  throw "Vendored Node.js not found at $nodeExe. Either run `codegraph upgrade` to restore it, or install Node.js (https://nodejs.org/) and change this script to use the system node + `npx mcp-remote`."
}

$proxyPath = Join-Path $PSScriptRoot 'linear-mcp-proxy.mjs'
if (-not (Test-Path -LiteralPath $proxyPath)) {
  throw "Proxy script not found at $proxyPath"
}

# Hand off to Node. Stdio is inherited, so JSON-RPC flows through.
& $nodeExe $proxyPath
exit $LASTEXITCODE
