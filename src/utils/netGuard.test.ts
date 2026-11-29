import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bindHost, isAllowedOrigin } from './netGuard.js';

test('without a token the server is reachable only from this machine', () => {
  assert.equal(bindHost(undefined), '127.0.0.1');
  assert.equal(bindHost(''), '127.0.0.1');
  assert.equal(bindHost('chosen-by-the-owner'), '0.0.0.0');
});

test('another website cannot call the local API', () => {
  for (const ok of [undefined, 'http://localhost:5173', 'http://127.0.0.1:3001']) assert.equal(isAllowedOrigin(ok), true);
  for (const bad of ['https://evil.example', 'http://localhost.evil.example', 'http://192.168.1.20:5173']) assert.equal(isAllowedOrigin(bad), false);
});
