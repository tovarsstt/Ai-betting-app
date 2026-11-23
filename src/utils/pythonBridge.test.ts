import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnPythonJson, runPythonText, parseLooseJson } from './pythonBridge.js';

const dir = mkdtempSync(join(tmpdir(), 'pybridge-'));
const script = (name: string, body: string) => { const p = join(dir, name); writeFileSync(p, body); return p; };

test('python that exits without reading a large stdin does not crash the process (EPIPE)', async () => {
  const quick = script('quick.py', 'import sys\nprint("{\\"ok\\": 1}")\nsys.exit(0)\n');
  const big = JSON.stringify({ legs: Array.from({ length: 60000 }, (_, i) => ({ decimal: 2, selection: 'x' + i })) });
  let uncaught: Error | null = null;
  const h = (e: Error) => { uncaught = e; };
  process.on('uncaughtException', h);
  try {
    const r = await spawnPythonJson(quick, [], big);
    await new Promise(res => setTimeout(res, 300));
    assert.deepEqual(r, { ok: 1 });
    assert.equal(uncaught, null);
  } finally { process.off('uncaughtException', h); }
});

test('missing interpreter rejects instead of crashing (ENOENT)', async () => {
  let uncaught: Error | null = null;
  const h = (e: Error) => { uncaught = e; };
  process.on('uncaughtException', h);
  try {
    await assert.rejects(() => spawnPythonJson('x.py', [], null, 2000, { python: 'python3-does-not-exist' }), /ENOENT/);
    const t = await runPythonText('x.py', 2000, [], { python: 'python3-does-not-exist' });
    assert.equal(t.ok, false);
    await new Promise(res => setTimeout(res, 200));
    assert.equal(uncaught, null);
  } finally { process.off('uncaughtException', h); }
});

test('NaN/Infinity from json.dumps parse as null instead of failing the route', async () => {
  const s = script('nan.py', 'import json\nprint(json.dumps({"a": float("nan"), "b": [1, float("inf")], "c": -float("inf"), "s": "x: NaN, y"}))\n');
  assert.deepEqual(await spawnPythonJson(s, [], null), { a: null, b: [1, null], c: null, s: 'x: NaN, y' });
  assert.throws(() => parseLooseJson('{oops'));
});

test('timeout kills a hung child and rejects PY_TIMEOUT', async () => {
  const s = script('hang.py', 'import time\ntime.sleep(30)\n');
  const t0 = Date.now();
  await assert.rejects(() => spawnPythonJson(s, [], null, 400), /PY_TIMEOUT/);
  assert.ok(Date.now() - t0 < 3000);
});

test('output cap and error message from stderr', async () => {
  const flood = script('flood.py', 'import sys\nsys.stdout.write("x" * 5000000)\n');
  await assert.rejects(() => spawnPythonJson(flood, [], null, 10000, { maxBytes: 1_000_000 }), /PY_OUTPUT_TOO_LARGE/);
  const boom = script('boom.py', 'import sys\nsys.stderr.write("kaboom reason")\nsys.exit(2)\n');
  await assert.rejects(() => spawnPythonJson(boom, [], null), /kaboom reason/);
  const t = await runPythonText(boom, 5000);
  assert.equal(t.ok, false);
  assert.match(t.out, /kaboom/);
});
