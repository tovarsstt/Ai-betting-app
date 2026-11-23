import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DayCardCache, withBankroll } from './dayCardCache.js';

const card = () => ({ tickets: [], singles: [{ stake_pct: 2.5, stake_usd: 999 }, { stake_pct: 1.2 }], pass: false });

test('bankroll is applied on the way out, never part of the cache key (was: new bankroll = new paid fetch)', async () => {
  let runs = 0;
  const c = new DayCardCache(600_000);
  const run = async () => { runs++; await new Promise(r => setTimeout(r, 20)); return card(); };
  const [a, b, d] = await Promise.all([c.getOrRun('nba:', run), c.getOrRun('nba:', run), c.getOrRun('nba:', run)]);
  assert.equal(runs, 1);                               // three concurrent clicks share one run
  const e = await c.getOrRun('nba:', run);
  assert.equal(runs, 1); assert.equal(e.cached, true);
  assert.equal(a.cached || b.cached || d.cached, false);
  const s200 = (withBankroll(e.data, 200) as ReturnType<typeof card>).singles;
  const s1000 = (withBankroll(e.data, 1000) as ReturnType<typeof card>).singles;
  assert.deepEqual(s200.map(s => s.stake_usd), [5, 2.4]);
  assert.deepEqual(s1000.map(s => s.stake_usd), [25, 12]);
  assert.equal((withBankroll(e.data, undefined) as ReturnType<typeof card>).singles[0].stake_usd, undefined);
  assert.equal((e.data as ReturnType<typeof card>).singles[0].stake_usd, 999);   // cached value untouched
});

test('failed runs are not cached and do not wedge the key; TTL expires', async () => {
  let t = 0; let runs = 0;
  const c = new DayCardCache(1000, () => t);
  await assert.rejects(() => c.getOrRun('k', async () => { runs++; throw new Error('boom'); }), /boom/);
  await c.getOrRun('k', async () => { runs++; return card(); });
  assert.equal(runs, 2);
  t = 999; assert.equal((await c.getOrRun('k', async () => { runs++; return card(); })).cached, true);
  t = 1001; assert.equal((await c.getOrRun('k', async () => { runs++; return card(); })).cached, false);
  assert.equal(runs, 3);
});
