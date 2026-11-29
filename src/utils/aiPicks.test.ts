import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AI_STAMP, stripAiNumbers } from './aiPicks.js';

test('numbers the AI volunteers about a pick are removed at any depth, its text stays', () => {
  const raw = { selection: 'A -3', odds: '-110', why: 'sourced', win_prob: 0.71, EV: '+9%',
    legs: [{ pick: 'x', confidence_score: 88, units: '2U' }], nested: { kelly_stake: 3, note: 'ok' } };
  assert.deepEqual(stripAiNumbers(raw), { selection: 'A -3', odds: '-110', why: 'sourced', legs: [{ pick: 'x' }], nested: { note: 'ok' } });
});

test('the original object is not modified', () => {
  const raw = { win_prob: 0.5 };
  stripAiNumbers(raw);
  assert.deepEqual(raw, { win_prob: 0.5 });
});

test('every AI response is stamped as not validated', () => {
  assert.equal(AI_STAMP.model_validated, false);
  assert.match(AI_STAMP.ai_notice, /sin modelo validado/);
});
