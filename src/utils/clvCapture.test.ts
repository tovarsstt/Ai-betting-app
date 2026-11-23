import { test } from 'node:test';
import assert from 'node:assert/strict';
import { newCaptureMemo, pickNeedsLookup, recordLookup, inCaptureWindow } from './clvCapture.js';

const T0 = Date.parse('2026-11-22T12:00:00Z');
const H = 3_600_000;

test('unknown kickoff: look up once, retry only after 6h', () => {
  const m = newCaptureMemo();
  assert.equal(pickNeedsLookup('a', m, T0), true);
  recordLookup('a', m, null, T0);
  assert.equal(pickNeedsLookup('a', m, T0 + 15 * 60_000), false);
  assert.equal(pickNeedsLookup('a', m, T0 + 6 * H), true);
});
test('known kickoff days away: no fetch until the 30-min window opens', () => {
  const m = newCaptureMemo();
  const ko = new Date(T0 + 48 * H).toISOString();
  recordLookup('a', m, ko, T0);
  for (const dt of [15 * 60_000, 6 * H, 47 * H]) assert.equal(pickNeedsLookup('a', m, T0 + dt), false);
  assert.equal(pickNeedsLookup('a', m, T0 + 48 * H - 20 * 60_000), true);
  assert.equal(inCaptureWindow(ko, T0 + 48 * H - 20 * 60_000), true);
  assert.equal(pickNeedsLookup('a', m, T0 + 48 * H + 1000), false);   // kicked off: the pre-match close is gone
});
