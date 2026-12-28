// linear-mcp-proxy.mjs
//
// Self-contained stdio <-> HTTP MCP proxy for Linear's MCP server.
// Zero npm dependencies — uses Node 18+ built-ins (fetch, ReadableStream).
//
// Bridges:
//   stdio (OpenCode) --Content-Length framed JSON-RPC--> this process
//   this process --HTTP POST + SSE--> https://mcp.linear.app/mcp
//   response --JSON or SSE events--> back through stdio to OpenCode
//
// Auth: Bearer ${LINEAR_API_KEY} in Authorization header. The key must be
// in process.env at startup — set via Node's `--env-file=./.env` flag in
// the MCP command. (No top-level await here, deliberately: the previous
// .env bootstrap with `await readFile` raced with OpenCode's stdio handling
// and caused early exits. Synchronous env loading via the runtime flag is
// race-free.)
//
// Session: tracks Mcp-Session-Id returned by the initialize response.
//
// Debug: set LINEAR_PROXY_DEBUG=1 (in env or .env) to write a detailed
// trace of every stdin/stdout/fetch event to
// %TEMP%\linear-mcp-proxy-<pid>.log. Useful when OpenCode's spawn pattern
// differs from a manual spawn.

import { appendFileSync } from "node:fs";
import { tmpdir } from "node:os";

const DEBUG = !!process.env.LINEAR_PROXY_DEBUG;
const DEBUG_LOG = DEBUG
  ? `${tmpdir()}\\linear-mcp-proxy-${process.pid}.log`
  : null;
function dlog(msg) {
  if (!DEBUG) return;
  const ts = new Date().toISOString();
  try { appendFileSync(DEBUG_LOG, `[${ts}] ${msg}\n`); } catch {}
}
dlog(`proxy start pid=${process.pid} argv=${JSON.stringify(process.argv)} cwd=${process.cwd()}`);
dlog(`env LINEAR_API_KEY=${process.env.LINEAR_API_KEY ? "<set len=" + process.env.LINEAR_API_KEY.length + ">" : "<unset>"}`);

const API_KEY = process.env.LINEAR_API_KEY;
if (!API_KEY) {
  process.stderr.write("FATAL: LINEAR_API_KEY not set. Pass --env-file=./.env to node, or set it in the environment.\n");
  process.exit(2);
}

const REMOTE = "https://mcp.linear.app/mcp";

let sessionId = null;

// ---- stdio write side ----
function send(msg) {
  const body = JSON.stringify(msg);
  // Match the framing the client used. Most clients use LSP
  // (Content-Length) framing, but OpenCode on Windows uses raw newline-
  // delimited JSON, so we mirror its style back so it can parse us.
  if (framingMode === "newline") {
    dlog(`stdout<- (newline) body[0..120]=${body.slice(0, 120)}`);
    process.stdout.write(body + "\n");
  } else {
    const len = Buffer.byteLength(body, "utf8");
    dlog(`stdout<- Content-Length: ${len} body[0..120]=${body.slice(0, 120)}`);
    process.stdout.write(`Content-Length: ${len}\r\n\r\n${body}`);
  }
}

// Some HTTP-level Linear errors use JSON-RPC id:null. MCP stdio clients reject
// null response IDs, so associate such errors with the request we forwarded.
function withRequestId(message, requestId) {
  if (
    requestId !== undefined &&
    message &&
    typeof message === "object" &&
    message.id == null &&
    ("result" in message || "error" in message)
  ) {
    return { ...message, id: requestId };
  }
  return message;
}

// ---- HTTP forward ----
async function forward(msg) {
  const headers = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "Authorization": `Bearer ${API_KEY}`,
  };
  if (sessionId) headers["Mcp-Session-Id"] = sessionId;

  let resp;
  try {
    resp = await fetch(REMOTE, {
      method: "POST",
      headers,
      body: JSON.stringify(msg),
    });
  } catch (err) {
    if (msg.id !== undefined) {
      send({
        jsonrpc: "2.0",
        id: msg.id ?? null,
        error: { code: -32603, message: `Network error: ${err.message}` },
      });
    }
    return;
  }

  // Capture / refresh session ID for subsequent calls.
  const newSess = resp.headers.get("mcp-session-id");
  if (newSess) sessionId = newSess;

  const ct = resp.headers.get("content-type") || "";

  // Notifications (messages without an `id`) are fire-and-forget: the JSON-RPC
  // spec says the server must NOT send a response. Linear may still return a
  // 202 Accepted with an empty body — we consume and discard it instead of
  // forwarding the (malformed) body back to the client.
  const isNotification = msg.id === undefined;

  if (ct.includes("text/event-stream")) {
    await drainSSE(resp, msg.id);
    if (!isNotification) {
      // drainSSE forwards each event as it arrives; nothing more to do here.
    }
  } else {
    try {
      const data = await resp.json();
      if (isNotification) {
        dlog(`discarded upstream response to notification (id=undefined)`);
      } else {
        send(withRequestId(data, msg.id));
      }
    } catch (err) {
      if (!isNotification) {
        send({
          jsonrpc: "2.0",
          id: msg.id ?? null,
          error: { code: -32603, message: `Bad JSON from upstream: ${err.message}` },
        });
      } else {
        dlog(`discarded empty/malformed upstream response to notification: ${err.message}`);
      }
    }
  }
}

// Parse a text/event-stream response, dispatching each event's `data:` payload
// as a JSON-RPC message on stdio.
async function drainSSE(resp, requestId) {
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let dataAcc = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) !== -1) {
      const line = buf.slice(0, nl).replace(/\r$/, "");
      buf = buf.slice(nl + 1);
      if (line === "") {
        if (dataAcc) {
          const text = dataAcc.replace(/\n$/, "");
          try {
            const parsed = JSON.parse(text);
            if (parsed && typeof parsed === "object") {
              send(withRequestId(parsed, requestId));
            }
          } catch { /* ignore non-JSON events */ }
          dataAcc = "";
        }
      } else if (line.startsWith("data:")) {
        dataAcc += line.slice(5).replace(/^ /, "") + "\n";
      }
      // other SSE fields (event:, id:, retry:) are ignored — Linear's MCP
      // uses default event type and we only forward `data:` payloads.
    }
  }
}

// ---- stdio read side (Content-Length framing, per MCP spec) ----
let stdinBuf = Buffer.alloc(0);
let pendingRequests = 0;
let stdinClosed = false;

// Framing mode is auto-detected on the first chunk. Some MCP clients send
// LSP-style `Content-Length: N\r\n\r\n<json>` headers; others (notably
// OpenCode on Windows, observed Nov 2026) send raw JSON per line with no
// header at all. We support both.
let framingMode = null; // "lsp" | "newline" | null (not yet detected)

function tryExit() {
  // Exit cleanly only after stdin is closed AND every outstanding fetch()
  // has resolved (or failed). This prevents the parent from missing the
  // tail of responses when it shuts down by closing our stdin.
  if (stdinClosed && pendingRequests === 0) process.exit(0);
}

// Try to extract one complete JSON-RPC message from the buffer using the
// given framing mode. Returns { body, consume } where consume is the number
// of bytes to advance, or null if no complete message is available yet.
function extractMessage(buf, mode) {
  if (mode === "lsp") {
    const sep = buf.indexOf("\r\n\r\n");
    if (sep === -1) return null;
    const header = buf.slice(0, sep).toString("ascii");
    const m = header.match(/Content-Length:\s*(\d+)/i);
    if (!m) return { body: "", consume: sep + 4 }; // unknown header; skip
    const len = parseInt(m[1], 10);
    const total = sep + 4 + len;
    if (buf.length < total) return null;
    return { body: buf.slice(sep + 4, total).toString("utf8"), consume: total };
  }
  if (mode === "newline") {
    // First byte determines whether this is framed or newline-delimited.
    // Try LSP first (in case header arrived earlier); fall back to a
    // complete-JSON heuristic: scan for a balanced `{...}` and confirm it
    // parses.
    const lspSep = buf.indexOf("\r\n\r\n");
    if (lspSep !== -1) {
      const header = buf.slice(0, lspSep).toString("ascii");
      const m = header.match(/Content-Length:\s*(\d+)/i);
      if (m) {
        const len = parseInt(m[1], 10);
        const total = lspSep + 4 + len;
        if (buf.length < total) return null;
        return { body: buf.slice(lspSep + 4, total).toString("utf8"), consume: total };
      }
    }
    // Find the end of the first balanced top-level JSON object.
    // (Messages can contain nested objects; track brace depth and strings.)
    let depth = 0;
    let inStr = false;
    let escape = false;
    let end = -1;
    for (let i = 0; i < buf.length; i++) {
      const c = buf[i];
      if (inStr) {
        if (escape) { escape = false; continue; }
        if (c === 0x5c) { escape = true; continue; }
        if (c === 0x22) inStr = false;
      } else {
        if (c === 0x22) inStr = true;
        else if (c === 0x7b) depth++;
        else if (c === 0x7d) { depth--; if (depth === 0) { end = i + 1; break; } }
      }
    }
    if (end === -1) return null;
    return { body: buf.slice(0, end).toString("utf8"), consume: end };
  }
  return null;
}

process.stdin.on("data", (chunk) => {
  dlog(`stdin-> chunk ${chunk.length}B hex[0..40]=${chunk.subarray(0, Math.min(40, chunk.length)).toString("hex")} ascii=${chunk.toString("ascii").slice(0, 100).replace(/\n/g, "\\n").replace(/\r/g, "\\r")}`);
  stdinBuf = Buffer.concat([stdinBuf, chunk]);

  // Auto-detect framing on the first chunk. Skip a UTF-8 BOM if present,
  // then check whether the first non-whitespace byte is `{` (newline/JSON
  // framing) or `C` (Content-Length, LSP framing).
  if (framingMode === null) {
    let off = 0;
    if (stdinBuf.length >= 3 && stdinBuf[0] === 0xef && stdinBuf[1] === 0xbb && stdinBuf[2] === 0xbf) {
      off = 3;
    }
    while (off < stdinBuf.length && (stdinBuf[off] === 0x20 || stdinBuf[off] === 0x09 || stdinBuf[off] === 0x0a || stdinBuf[off] === 0x0d)) off++;
    if (off >= stdinBuf.length) return; // still just whitespace; wait for more
    const first = String.fromCharCode(stdinBuf[off]);
    if (first === "{") {
      framingMode = "newline";
    } else {
      // Default to LSP framing for any other start (Content-Length, etc.)
      framingMode = "lsp";
    }
    if (off > 0) stdinBuf = stdinBuf.slice(off);
    dlog(`framing mode detected: ${framingMode} (skipped ${off} BOM/whitespace bytes)`);
  }

  while (true) {
    const msg = extractMessage(stdinBuf, framingMode);
    if (!msg) return;
    stdinBuf = stdinBuf.slice(msg.consume);

    let parsed;
    try { parsed = JSON.parse(msg.body); } catch (err) {
      dlog(`JSON.parse failed: ${err.message} body=${msg.body.slice(0, 100)}`);
      continue;
    }
    dlog(`parsed msg method=${parsed?.method} id=${parsed?.id}`);
    pendingRequests++;
    forward(parsed)
      .catch((err) => {
        send({
          jsonrpc: "2.0",
          id: parsed.id ?? null,
          error: { code: -32603, message: `Proxy error: ${err.message}` },
        });
      })
      .finally(() => {
        pendingRequests--;
        tryExit();
      });
  }
});

process.stdin.on("end", () => {
  dlog(`stdin end (closed)`);
  stdinClosed = true;
  tryExit();
});
process.stdin.on("close", () => dlog(`stdin close`));
process.on("SIGTERM", () => { dlog(`SIGTERM`); process.exit(0); });
process.on("SIGINT", () => { dlog(`SIGINT`); process.exit(0); });
process.on("exit", (code) => dlog(`process exit code=${code}`));
dlog(`proxy ready, waiting for stdin`);
