import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeSharpGaps, sharpScanPayload, type BookEvent } from './sharpGaps.js';

const implied = (a: number) => (a > 0 ? 100 / (a + 100) : -a / (-a + 100));
const devig = (o: Array<{ name: string; price: number }>) => {
  const raw = o.map(x => implied(x.price));
  const sum = raw.reduce((s, x) => s + x, 0);
  return new Map(o.map((x, i) => [x.name, raw[i] / sum]));
};

const event = (dkSpread: number): BookEvent => ({
  home_team: 'H', away_team: 'A',
  bookmakers: [
    { key: 'pinnacle', markets: [{ key: 'spreads', outcomes: [{ name: 'H', price: -150, point: -3 }, { name: 'A', price: 130, point: 3 }] }] },
    { key: 'draftkings', markets: [{ key: 'spreads', outcomes: [{ name: 'H', price: 100, point: dkSpread }, { name: 'A', price: -120, point: -dkSpread }] }] },
  ],
});

test('a same-line price gap is reported with its minimum acceptable price', () => {
  const payload = sharpScanPayload('NFL', computeSharpGaps([event(-3)], devig));
  assert.equal(payload.best_ev_plays.length, 1);
  assert.match(payload.best_ev_plays[0].bet, /^H -3/);
});

test('a different spread number is not compared', () => {
  assert.deepEqual(computeSharpGaps([event(-4.5)], devig), []);
});

test('steam moves and reverse line movement are never produced without opening lines', () => {
  const payload = sharpScanPayload('NFL', computeSharpGaps([event(-3)], devig));
  assert.deepEqual([payload.steam_moves, payload.rlm], [[], []]);
});
