import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { buildLintContext, etWeekday } from './lintContext.js';

const legs = [{ decimal: 2.5 }, { decimal: 2.4 }];

test('context carries odds (product), legs, type, league — the fields day_guard leak rules read', () => {
  const c = buildLintContext(legs, { sport: 'NBA', weekday: 'Sun' });
  assert.equal(c.odds, 6);
  assert.equal(c.legs, 2);
  assert.equal(c.type, 'multi');
  assert.equal(c.league, 'NBA');
  assert.equal(c.weekday, 'Sun');
  assert.equal(buildLintContext([{ decimal: 1.8 }], {}).type, 'single');
});
test('sport/league vocabulary matches the Stake history', () => {
  assert.deepEqual([buildLintContext(legs, { sport: 'tennis' }).sport, buildLintContext(legs, { sport: 'TENNIS' }).league], ['tennis', 'Tenis (ATP/WTA)']);
  assert.equal(buildLintContext(legs, { sport: 'UCL' }).sport, 'soccer');
  assert.equal(buildLintContext(legs, { sport: 'CFB' }).league, 'NCAAF');
  assert.equal(buildLintContext(legs, { sport: 'NBA', league: 'Custom' }).league, 'Custom');
});
test('garbage is dropped, not forwarded', () => {
  const c = buildLintContext(legs, { weekday: 'Funday', stake: -3, type: 'x', odds: 'abc', legs: 1e9, single_game: 'yes', sport: { a: 1 } });
  assert.equal(c.weekday, etWeekday());
  assert.ok(!('stake' in c) && !('single_game' in c) && !('sport' in c));
  assert.equal(c.type, 'multi'); assert.equal(c.odds, 6); assert.equal(c.legs, 2);
  assert.equal(buildLintContext(legs, { odds: 7.5, legs: 3, type: 'sgm', stake: 12, single_game: true }).odds, 7.5);
});

// Contract test against the real day_guard: a synthetic history with a losing NBA league
// and a losing 5-10 odds band must produce the league and odds-band WARNs ONLY when the
// context carries league/odds (the old server context had weekday only).
test('day_guard fires league + odds-band leak rules from the built context', () => {
  const py = `
import json, sys
sys.path.insert(0, ${JSON.stringify(resolve(process.cwd(), 'scripts'))})
import pandas as pd, slip_linter as sl
ctx = json.loads(sys.argv[1])
rows = [dict(date='2026-11-%02d' % (1 + i % 20), league='NBA', sport='NBA', odds=6.0, legs=2, type='multi', stake=10.0, payout=0.0, dow='Sun') for i in range(40)]
df = pd.DataFrame(rows)
print(json.dumps(sl.day_guard(ctx, df)))
`;
  const run = (ctx: object) => JSON.parse(execFileSync('python3', ['-B', '-c', py, JSON.stringify(ctx)], { encoding: 'utf8', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } })) as string[];
  const old = run({ weekday: 'Sun' });
  assert.equal(old.filter(w => /NBA:|ticket odds/.test(w)).length, 0);
  const full = run(buildLintContext(legs, { sport: 'NBA', weekday: 'Mon' }));
  assert.ok(full.some(w => w.startsWith('WARN NBA:')), JSON.stringify(full));
  assert.ok(full.some(w => w.includes('ticket odds 5-10')), JSON.stringify(full));
});
