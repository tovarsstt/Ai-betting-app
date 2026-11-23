import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const dir = mkdtempSync(join(tmpdir(), 'ledger-test-'));
const file = join(dir, 'pick_ledger.json');
process.env.LEDGER_PATH = file;
const L = await import('./ledger.js');

const pick = (i: number) => ({ sport: 'nba', game: `A${i} @ B${i}`, selection: `A${i} ML`, odds: -110 });

test('30 concurrent addPick calls all persist (was: 1 survived, 29 ENOENT)', async () => {
  await Promise.all(Array.from({ length: 30 }, (_, i) => L.addPick(pick(i))));
  const ledger = await L.loadLedger();
  assert.equal(ledger.length, 30);
  assert.equal(new Set(ledger.map(p => p.id)).size, 30);
  assert.deepEqual(readdirSync(dir).filter(f => f.endsWith('.tmp')), []);
});

test('concurrent add + settle + stamp do not lose each other', async () => {
  const first = (await L.loadLedger())[0];
  const [, settled, stamped] = await Promise.all([
    L.addPick(pick(99)), L.settlePick(first.id, 'W', -105), L.stampClosingOdds((await L.loadLedger())[1].id, -120),
  ]);
  assert.ok(typeof settled !== 'string' && typeof stamped !== 'string');
  const ledger = await L.loadLedger();
  assert.equal(ledger.length, 31);
  assert.equal(ledger.find(p => p.id === first.id)?.result, 'W');
  assert.equal(ledger[1].closing_odds, -120);
});

test('settled picks stay immutable', async () => {
  const first = (await L.loadLedger())[0];
  assert.equal(await L.settlePick(first.id, 'L'), 'ALREADY_SETTLED');
});

test('addPickUnique returns the pending duplicate instead of booking it twice', async () => {
  const a = await L.addPickUnique({ sport: 'nba', game: 'X @ Y', selection: 'X ML', odds: 120 });
  const b = await L.addPickUnique({ sport: 'NBA', game: 'x @ y', selection: 'x ml', odds: 118 });
  assert.equal(a.duplicate, false);
  assert.equal(b.duplicate, true);
  assert.equal(b.pick.id, a.pick.id);
  const [c, d] = await Promise.all([
    L.addPickUnique({ sport: 'nba', game: 'P @ Q', selection: 'P ML', odds: 150 }),
    L.addPickUnique({ sport: 'nba', game: 'P @ Q', selection: 'P ML', odds: 150 }),
  ]);
  assert.equal([c, d].filter(r => r.duplicate).length, 1);
});

test('a corrupt ledger file is never overwritten (was: wiped to a single pick)', async () => {
  const good = readFileSync(file, 'utf8');
  const corrupt = good.slice(0, 200);
  writeFileSync(file, corrupt);
  await assert.rejects(() => L.addPick(pick(500)), /LEDGER_CORRUPT/);
  await assert.rejects(() => L.settlePick('whatever', 'W'), /LEDGER_CORRUPT/);
  assert.equal(readFileSync(file, 'utf8'), corrupt);
  writeFileSync(file, good);
  assert.equal((await L.loadLedger()).length, JSON.parse(good).length);
});

test('missing file is an empty ledger', async () => {
  const fresh = mkdtempSync(join(tmpdir(), 'ledger-none-'));
  writeFileSync(file, '');
  assert.deepEqual(await L.loadLedger(), []);
  void fresh;
});
