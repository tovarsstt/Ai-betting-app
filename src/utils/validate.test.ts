import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseLedgerPick, parseSettle, parseBankInputs, validateLegs, parseCliText, parseCliNumber, normalizeKnownSport, isAmericanOdds, toFiniteNumber } from './validate.js';

const base = { sport: 'NBA', game: 'A @ B', selection: 'A ML', odds: -110 };

test('ledger pick: valid input, defaults', () => {
  const r = parseLedgerPick(base);
  assert.ok(r.ok && r.value.stake_units === 1 && r.value.predicted_prob === null);
});
test('ledger pick: rejects negative / zero / NaN / huge stake (was: negative accepted, NaN silently 1)', () => {
  for (const s of [-5, 0, 'abc', 1e9, NaN]) assert.equal(parseLedgerPick({ ...base, stake_units: s }).ok, false, String(s));
  assert.ok(parseLedgerPick({ ...base, stake_units: '2.5' }).ok);
});
test('ledger pick: predicted_prob must be (0,1), not a percent', () => {
  for (const p of [0, 1, 62, -0.1, 'x']) assert.equal(parseLedgerPick({ ...base, predicted_prob: p }).ok, false, String(p));
  assert.ok(parseLedgerPick({ ...base, predicted_prob: 0.61 }).ok);
});
test('ledger pick: American odds only; strings typed', () => {
  for (const o of [0, 50, -99, 1.9, 'abc', null, undefined]) assert.equal(parseLedgerPick({ ...base, odds: o }).ok, false, String(o));
  assert.equal(parseLedgerPick({ ...base, sport: { a: 1 } }).ok, false);
  assert.equal(parseLedgerPick(undefined).ok, false);
  assert.ok(isAmericanOdds(100) && isAmericanOdds(-100) && !isAmericanOdds(99.9));
});
test('settle: closing odds validated', () => {
  assert.ok(parseSettle({ id: 'a', result: 'W' }).ok);
  assert.ok(parseSettle({ id: 'a', result: 'L', closing_odds: -120 }).ok);
  assert.equal(parseSettle({ id: 'a', result: 'L', closing_odds: 1.8 }).ok, false);
  assert.equal(parseSettle({ id: 'a', result: 'X' }).ok, false);
});
test('bank inputs', () => {
  assert.deepEqual(parseBankInputs({}), { ok: true, value: {} });
  assert.equal(parseBankInputs({ n_tickets: 0 }).ok, false);
  assert.equal(parseBankInputs({ n_tickets: 1e6 }).ok, false);
  assert.equal(parseBankInputs({ n_tickets: null, bankroll: -5 }).ok, false);
  assert.equal(parseBankInputs({ bankroll: 'abc' }).ok, false);
  assert.deepEqual(parseBankInputs({ n_tickets: 3, bankroll: '250.5' }), { ok: true, value: { n_tickets: 3, bankroll: 250.5 } });
});
test('legs', () => {
  assert.equal(validateLegs([{ decimal: 2 }]), null);
  assert.equal(validateLegs([]), 'NEED_LEGS');
  assert.equal(validateLegs([{ decimal: 1 }]), 'BAD_DECIMAL');
  assert.equal(validateLegs([{ decimal: NaN }]), 'BAD_DECIMAL');
  assert.match(String(validateLegs(Array.from({ length: 1_000_000 }, () => ({ decimal: 2 })))), /TOO_MANY_LEGS/);
});
test('cli text/number: leading dash rejected (argparse flag injection)', () => {
  assert.equal(parseCliText('--json', 'home').ok, false);
  assert.equal(parseCliText(' -h', 'home').ok, false);
  assert.ok(parseCliText('Jannik Sinner', 'home').ok);
  assert.equal(parseCliText('a\nb', 'home').ok, false);
  assert.equal(parseCliNumber('abc', 'price', 1, 1000).ok, false);
  assert.ok(parseCliNumber('1.85', 'price', 1, 1000).ok);
  assert.ok(Number.isNaN(toFiniteNumber('')) && Number.isNaN(toFiniteNumber(null)));
});
test('known sport only', () => {
  const known = { NBA: 1, NFL: 2 };
  assert.equal(normalizeKnownSport('nba', known), 'NBA');
  assert.equal(normalizeKnownSport('nba2', known), null);
  assert.equal(normalizeKnownSport('constructor', known), null);
  assert.equal(normalizeKnownSport('ALL', known, ['ALL']), 'ALL');
});
