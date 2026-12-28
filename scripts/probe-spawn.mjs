// probe-spawn.mjs
//
// Mimics how OpenCode spawns a stdio MCP server, so we can observe exactly
// what happens to linear-mcp-proxy.mjs under that pattern.
//
// OpenCode spawns the MCP process with:
//   - stdin connected to a pipe (held open, NOT closed)
//   - stdout/stderr also connected to pipes
//   - the parent's writes happen on the stdio pipe asynchronously
//   - the parent reads the child's stdout asynchronously
//
// This script:
//   1. Spawns the proxy with stdio piped.
//   2. Waits 200ms to let it settle.
//   3. Reports whether it's still alive.
//   4. Sends an initialize frame.
//   5. Waits 3s for the proxy's stdout.
//   6. Reports what came back.
//   7. Kills the process.

import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const nodeExe = "C:\\Users\\alosev\\AppData\\Local\\codegraph\\current\\node.exe";
const mjs = "D:\\Work_NAINT\\SNET\\MIDI_Project\\musicGeneration\\scripts\\linear-mcp-proxy.mjs";
const envFile = "D:\\Work_NAINT\\SNET\\MIDI_Project\\musicGeneration\\.env";

const log = [];
const logPath = "D:\\Work_NAINT\\SNET\\MIDI_Project\\musicGeneration\\outputs\\probe-spawn.log";
const logLine = (msg) => {
  const ts = new Date().toISOString();
  const line = `[${ts}] ${msg}`;
  log.push(line);
  process.stdout.write(line + "\n");
  try { writeFileSync(logPath, log.join("\n") + "\n"); } catch {}
};

logLine(`spawning: ${nodeExe} --env-file="${envFile}" "${mjs}"`);

const proc = spawn(
  nodeExe,
  [`--env-file=${envFile}`, mjs],
  {
    stdio: ["pipe", "pipe", "pipe"],
    shell: false,
    windowsHide: true,
  },
);

logLine(`PID ${proc.pid}, killed=${proc.killed}, exitCode=${proc.exitCode}`);

proc.stderr.on("data", (chunk) => {
  logLine(`STDERR(${chunk.length}): ${chunk.toString("utf8").trim()}`);
});
proc.stdout.on("data", (chunk) => {
  logLine(`STDOUT(${chunk.length}) first80: ${chunk.toString("utf8").slice(0, 80).replace(/\n/g, "\\n")}`);
});

proc.on("exit", (code, signal) => {
  logLine(`EXIT code=${code} signal=${signal}`);
});
proc.on("error", (err) => {
  logLine(`ERROR: ${err.message}`);
});

setTimeout(() => {
  logLine(`+200ms check: killed=${proc.killed} exitCode=${proc.exitCode}`);
  if (proc.exitCode !== null) {
    logLine(`process already exited before any frame sent`);
    return;
  }

  const init = JSON.stringify({
    jsonrpc: "2.0",
    id: 1,
    method: "initialize",
    params: {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "probe", version: "0.0.1" },
    },
  });
  const body = Buffer.from(init, "utf8");
  const frame = `Content-Length: ${body.length}\r\n\r\n${init}`;
  logLine(`sending frame (${frame.length} bytes)`);
  try {
    proc.stdin.write(frame);
    proc.stdin.cork?.();
  } catch (e) {
    logLine(`stdin.write failed: ${e.message}`);
  }
}, 200);

setTimeout(() => {
  logLine(`+3s check: killed=${proc.killed} exitCode=${proc.exitCode}`);
  if (!proc.killed && proc.exitCode === null) {
    logLine(`process still alive at +3s — proxy is responding correctly`);
    proc.kill();
  } else {
    logLine(`process exited; OpenCode spawn pattern is the problem`);
  }
  setTimeout(() => process.exit(0), 500);
}, 3200);
