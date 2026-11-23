// ── Python bridge — spawn a script, feed stdin, parse its JSON stdout ─────────
// Extracted from server.ts so the crash paths below are testable. The long-lived
// server must survive ANY child failure:
//   • python exits before reading a large stdin  -> stdin 'error' (EPIPE) is an
//     uncaught exception on the stream and killed the whole process;
//   • the interpreter is missing                  -> child 'error' (ENOENT), same;
//   • a script prints NaN/Infinity (json.dumps default) -> JSON.parse threw and
//     the route returned a generic 500 for an otherwise good answer;
//   • runaway output / hung child                 -> bounded, killed.
import { spawn } from 'node:child_process';

const MAX_STDOUT_BYTES = 20 * 1024 * 1024;

export interface PyRunOptions {
  /** working directory for the child (default: inherit) */
  cwd?: string;
  /** interpreter (default python3) */
  python?: string;
  /** stdout cap in bytes (default 20 MB) */
  maxBytes?: number;
}

// Python's json.dumps emits bare NaN / Infinity / -Infinity — valid Python, invalid JSON.
// Only a FALLBACK after strict JSON.parse fails, so well-formed output is untouched.
export function parseLooseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch (strictErr) {
    // String-aware: string literals are matched first and kept verbatim, so a "NaN" inside text survives.
    const patched = text.replace(/"(?:[^"\\]|\\.)*"|-?\b(?:NaN|Infinity)\b/g, m => (m.startsWith('"') ? m : 'null'));
    if (patched === text) throw strictErr;
    return JSON.parse(patched);
  }
}

function runChild(
  script: string,
  args: string[],
  stdin: string | null,
  timeoutMs: number,
  opts: PyRunOptions,
  onClose: (out: string, err: string, code: number | null) => void,
  fail: (e: Error) => void,
): void {
  const maxBytes = opts.maxBytes ?? MAX_STDOUT_BYTES;
  let py;
  try {
    py = spawn(opts.python ?? 'python3', [script, ...args], opts.cwd ? { cwd: opts.cwd } : undefined);
  } catch (e) {
    fail(e instanceof Error ? e : new Error(String(e)));
    return;
  }
  let out = '';
  let err = '';
  let bytes = 0;
  let done = false;
  const timer = setTimeout(() => {
    finish(() => fail(new Error('PY_TIMEOUT')));
    py.kill();
    // A script stuck in native code can ignore SIGTERM — make sure it dies.
    setTimeout(() => { try { py.kill('SIGKILL'); } catch { /* already gone */ } }, 2_000).unref();
  }, timeoutMs);
  function finish(fn: () => void): void {
    if (done) return;
    done = true;
    clearTimeout(timer);
    fn();
  }

  py.stdout.on('data', (c: Buffer) => {
    bytes += c.length;
    if (bytes > maxBytes) {
      finish(() => fail(new Error('PY_OUTPUT_TOO_LARGE')));
      py.kill();
      return;
    }
    out += c.toString();
  });
  py.stderr.on('data', (c: Buffer) => { if (err.length < 8_000) err += c.toString(); });
  // EPIPE when the child dies before consuming stdin — the 'close' handler reports the real cause.
  py.stdin.on('error', () => { /* swallowed on purpose */ });
  py.on('error', (e) => finish(() => fail(e)));
  py.on('close', (code) => finish(() => onClose(out, err, code)));

  if (stdin != null) py.stdin.write(stdin);
  py.stdin.end();
}

/** Spawn `python3 script ...args`, write `stdin`, resolve with the parsed JSON stdout. Never throws synchronously; never emits an uncaught error. */
export function spawnPythonJson(
  script: string, args: string[], stdin: string | null, timeoutMs = 8_000, opts: PyRunOptions = {},
): Promise<unknown> {
  return new Promise((resolve, reject) => {
    runChild(script, args, stdin, timeoutMs, opts,
      (out, err) => {
        try { resolve(parseLooseJson(out.trim())); }
        catch { reject(new Error(err.trim().slice(-300) || 'PY_PARSE_FAILED')); }
      },
      (e) => reject(e));
  });
}

/** Spawn a script for its side effects (fetchers / refreshers): { ok: exit code 0, out: last 400 chars of stdout+stderr }. Never rejects. */
export function runPythonText(
  script: string, timeoutMs: number, args: string[] = [], opts: PyRunOptions = {},
): Promise<{ ok: boolean; out: string }> {
  return new Promise((resolve) => {
    runChild(script, args, null, timeoutMs, { ...opts, maxBytes: opts.maxBytes ?? 4 * 1024 * 1024 },
      (out, err, code) => resolve({ ok: code === 0, out: (out + err).slice(-400) }),
      (e) => resolve({ ok: false, out: e.message === 'PY_TIMEOUT' ? 'timeout' : e.message.slice(0, 400) }));
  });
}
