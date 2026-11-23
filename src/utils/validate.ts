// ── Request-body validation for the betting-critical routes ────────────────────
// Pure functions (no express) so every rule is unit-tested. A bad number that
// reaches the ledger or a Python engine is wrong money later, so routes reject it
// with a 400 instead of coercing it (`Number(x) || 1`, negative stakes, 1e9 legs).

export type Parsed<T> = { ok: true; value: T } | { ok: false; message: string };
const bad = (message: string): { ok: false; message: string } => ({ ok: false, message });

/** American odds are never inside (-100, +100). */
export function isAmericanOdds(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n) && Math.abs(n) >= 100 && Math.abs(n) <= 1_000_000;
}

/** Number from a JSON number or numeric string; NaN otherwise ('' and null are NOT 0). */
export function toFiniteNumber(v: unknown): number {
  if (typeof v === 'number') return v;
  if (typeof v === 'string' && v.trim() !== '') return Number(v);
  return NaN;
}

function cleanText(v: unknown, field: string, max = 200): Parsed<string> {
  if (typeof v !== 'string' || !v.trim()) return bad(`${field} must be a non-empty string`);
  if (v.length > max) return bad(`${field} too long (max ${max})`);
  return { ok: true, value: v };
}

export interface LedgerPickInput {
  sport: string; game: string; selection: string; odds: number; stake_units: number;
  source?: string; predicted_prob: number | null;
  market_key?: string; outcome?: string; point?: number | null;
}

export const MAX_STAKE_UNITS = 1000;

export function parseLedgerPick(body: unknown): Parsed<LedgerPickInput> {
  const b = (body && typeof body === 'object' ? body : {}) as Record<string, unknown>;
  const sport = cleanText(b.sport, 'sport', 40); if (!sport.ok) return sport;
  const game = cleanText(b.game, 'game'); if (!game.ok) return game;
  const selection = cleanText(b.selection, 'selection'); if (!selection.ok) return selection;
  const odds = toFiniteNumber(b.odds);
  if (!isAmericanOdds(odds)) return bad('valid American odds required (|odds| >= 100)');

  let stake = 1;
  if (b.stake_units != null && b.stake_units !== '') {
    stake = toFiniteNumber(b.stake_units);
    if (!(stake > 0 && stake <= MAX_STAKE_UNITS)) return bad(`stake_units must be > 0 and <= ${MAX_STAKE_UNITS}`);
  }
  let prob: number | null = null;
  if (b.predicted_prob != null && b.predicted_prob !== '') {
    prob = toFiniteNumber(b.predicted_prob);
    if (!(prob > 0 && prob < 1)) return bad('predicted_prob must be a probability in (0,1) — not a percent');
  }
  const out: LedgerPickInput = { sport: sport.value, game: game.value, selection: selection.value, odds, stake_units: stake, predicted_prob: prob };
  if (b.source != null) { const s = cleanText(b.source, 'source', 40); if (!s.ok) return s; out.source = s.value; }
  if (b.market_key != null && b.market_key !== '') { const s = cleanText(b.market_key, 'market_key', 40); if (!s.ok) return s; out.market_key = s.value; }
  if (b.outcome != null && b.outcome !== '') { const s = cleanText(b.outcome, 'outcome'); if (!s.ok) return s; out.outcome = s.value; }
  if (b.point != null && b.point !== '') {
    const p = toFiniteNumber(b.point);
    if (!Number.isFinite(p)) return bad('point must be a finite number');
    out.point = p;
  }
  return { ok: true, value: out };
}

export function parseSettle(body: unknown): Parsed<{ id: string; result: 'W' | 'L' | 'P'; closing_odds?: number }> {
  const b = (body && typeof body === 'object' ? body : {}) as Record<string, unknown>;
  if (typeof b.id !== 'string' || !b.id) return bad('id and result (W/L/P) required');
  if (b.result !== 'W' && b.result !== 'L' && b.result !== 'P') return bad('id and result (W/L/P) required');
  if (b.closing_odds == null || b.closing_odds === '') return { ok: true, value: { id: b.id, result: b.result } };
  const c = toFiniteNumber(b.closing_odds);
  if (!isAmericanOdds(c)) return bad('closing_odds must be American odds (|odds| >= 100)');
  return { ok: true, value: { id: b.id, result: b.result, closing_odds: c } };
}

// ── bank-builder ──────────────────────────────────────────────────────────────
export const MAX_SLATE_ITEMS = 100;   // combinations(pool, 3) is cubic — 100 items = 161k combos
export const MAX_BANKROLL = 1e9;

export interface BankInputs { n_tickets?: number; bankroll?: number }
export function parseBankInputs(body: Record<string, unknown>): Parsed<BankInputs> {
  const out: BankInputs = {};
  if (body.n_tickets != null && body.n_tickets !== '') {
    const n = toFiniteNumber(body.n_tickets);
    if (!Number.isInteger(n) || n < 1 || n > 10) return bad('n_tickets must be an integer 1-10');
    out.n_tickets = n;
  }
  if (body.bankroll != null && body.bankroll !== '') {
    const b = toFiniteNumber(body.bankroll);
    if (!(b > 0 && b <= MAX_BANKROLL)) return bad('bankroll must be a number > 0');
    out.bankroll = b;
  }
  return { ok: true, value: out };
}

// ── slip linter ───────────────────────────────────────────────────────────────
export const MAX_LINT_LEGS = 30;
export function validateLegs(legs: unknown): string | null {
  if (!Array.isArray(legs) || legs.length === 0) return 'NEED_LEGS';
  if (legs.length > MAX_LINT_LEGS) return `TOO_MANY_LEGS (max ${MAX_LINT_LEGS})`;
  for (const l of legs as Array<Record<string, unknown>>) {
    if (!l || typeof l.decimal !== 'number' || !Number.isFinite(l.decimal) || !(l.decimal > 1) || l.decimal > 10_000) return 'BAD_DECIMAL';
    if (l.selection != null && typeof l.selection !== 'string') return 'BAD_SELECTION';
  }
  return null;
}

// ── CLI-bound strings (kill-test) ─────────────────────────────────────────────
/** A value that will become an argv entry: no leading '-' (argparse would read it as a flag), bounded, no control chars. */
export function parseCliText(v: unknown, field: string, max = 80): Parsed<string> {
  const t = cleanText(v, field, max);
  if (!t.ok) return t;
  if (t.value.trim().startsWith('-')) return bad(`${field} must not start with '-'`);
  // eslint-disable-next-line no-control-regex
  if (/[\u0000-\u001f]/.test(t.value)) return bad(`${field} contains control characters`);
  return t;
}

export function parseCliNumber(v: unknown, field: string, min: number, max: number): Parsed<number> {
  const n = toFiniteNumber(v);
  if (!(n >= min && n <= max)) return bad(`${field} must be a number in [${min}, ${max}]`);
  return { ok: true, value: n };
}

/** Sport param for quota-metered routes: only keys we actually have. Prevents unknown strings falling through to NBA under a fresh cache key (= a fresh paid call). */
export function normalizeKnownSport(raw: unknown, known: Record<string, unknown>, extra: string[] = []): string | null {
  const s = String(raw ?? '').trim().toUpperCase();
  if (!s) return null;
  return (Object.prototype.hasOwnProperty.call(known, s) || extra.includes(s)) ? s : null;
}
