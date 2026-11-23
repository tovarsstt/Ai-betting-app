// ── Context handed to slip_linter.day_guard ────────────────────────────────────
// day_guard's data-driven leak rules read `league`, `odds` (combined decimal of the
// ticket), `legs` (count) and `type` from the context. The server used to send only
// `weekday`, so none of those rules could ever fire. This builds the full context
// from the legs themselves so every caller (route, prophet auto-lint) carries them.

export interface LintLeg { decimal: number; selection?: string }
export interface LintContext {
  weekday?: string; sport?: string; league?: string; type?: string;
  stake?: number; single_game?: boolean; odds?: number; legs?: number;
}

const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

export function etWeekday(now = new Date()): string {
  return new Intl.DateTimeFormat('en-US', { weekday: 'short', timeZone: 'America/New_York' }).format(now).slice(0, 3);
}

// UI sport tab -> the vocabulary of data/stake_history/bets.csv (`sport`) and of
// stake_pnl.classify (`league`). Anything unmapped is passed through unchanged
// (an unknown sport simply matches no history rows — no false warning).
const HISTORY_SPORT: Record<string, string> = { TENNIS: 'tennis', SOCCER: 'soccer', UCL: 'soccer' };
const HISTORY_LEAGUE: Record<string, string> = {
  NFL: 'NFL', NBA: 'NBA', WNBA: 'WNBA', MLB: 'MLB', CFB: 'NCAAF', NCAAF: 'NCAAF', TENNIS: 'Tenis (ATP/WTA)',
};

const str = (v: unknown, max = 60): string | undefined =>
  typeof v === 'string' && v.trim() && v.length <= max ? v.trim() : undefined;

export function buildLintContext(legs: LintLeg[], ctx: unknown = {}, now = new Date()): LintContext {
  const c = (ctx && typeof ctx === 'object' ? ctx : {}) as Record<string, unknown>;
  const out: LintContext = {};

  const wd = str(c.weekday, 3);
  out.weekday = wd && WEEKDAYS.includes(wd) ? wd : etWeekday(now);

  const sportRaw = str(c.sport);
  if (sportRaw) out.sport = HISTORY_SPORT[sportRaw.toUpperCase()] ?? sportRaw;
  out.league = str(c.league) ?? (sportRaw ? HISTORY_LEAGUE[sportRaw.toUpperCase()] : undefined);

  const type = str(c.type, 10)?.toLowerCase();
  out.type = type && ['single', 'multi', 'sgm'].includes(type) ? type : (legs.length === 1 ? 'single' : 'multi');

  // combined ticket odds: the caller's explicit value wins (e.g. a Stake price), else the product of the legs
  const given = typeof c.odds === 'number' && Number.isFinite(c.odds) && c.odds > 1 ? c.odds : undefined;
  const product = legs.reduce((p, l) => p * l.decimal, 1);
  out.odds = given ?? (Number.isFinite(product) ? Math.round(product * 1000) / 1000 : undefined);
  out.legs = legs.length;   // always the real count — a caller-supplied number can only be wrong

  if (typeof c.stake === 'number' && Number.isFinite(c.stake) && c.stake > 0) out.stake = c.stake;
  if (c.single_game === true) out.single_game = true;

  for (const k of Object.keys(out) as Array<keyof LintContext>) if (out[k] === undefined) delete out[k];
  return out;
}
