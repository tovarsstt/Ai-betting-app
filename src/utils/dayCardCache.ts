// ── Live day-card cache ────────────────────────────────────────────────────────
// A live day card costs Odds API credits (the python fetchers hit the API directly).
//   • The cached value is bankroll-FREE: bankroll only scales the Kelly stakes
//     (python: stake_usd = round(bankroll * stake_pct / 100, 2)), so it is applied on
//     the way out. It used to be part of the cache key, so every new bankroll typed
//     into the box re-billed the API.
//   • Concurrent requests for one key share ONE run (double-click / two tabs).
//   • Bounded: expired entries are pruned on write.

interface Single { stake_pct?: number; stake_usd?: number }

export function withBankroll(data: unknown, bankroll: number | undefined): unknown {
  const out = structuredClone(data) as { singles?: Single[] } | null;
  if (!out || !Array.isArray(out.singles)) return out;
  for (const s of out.singles) {
    if (bankroll !== undefined && typeof s.stake_pct === 'number') s.stake_usd = Math.round(bankroll * s.stake_pct) / 100;
    else delete s.stake_usd;
  }
  return out;
}

export class DayCardCache {
  private store = new Map<string, { at: number; data: unknown }>();
  private inflight = new Map<string, Promise<unknown>>();
  private ttlMs: number;
  private now: () => number;
  constructor(ttlMs: number, now: () => number = Date.now) { this.ttlMs = ttlMs; this.now = now; }

  /** Fresh cached value for key, else null. */
  peek(key: string): unknown | null {
    const hit = this.store.get(key);
    return hit && this.now() - hit.at < this.ttlMs ? hit.data : null;
  }

  /** Cached value, or the single in-flight/new run of `run`. Failed runs are not cached. */
  async getOrRun(key: string, run: () => Promise<unknown>): Promise<{ data: unknown; cached: boolean }> {
    const hit = this.peek(key);
    if (hit !== null) return { data: hit, cached: true };
    let pending = this.inflight.get(key);
    if (!pending) {
      pending = run()
        .then((data) => {
          for (const [k, v] of this.store) if (this.now() - v.at >= this.ttlMs) this.store.delete(k);
          this.store.set(key, { at: this.now(), data });
          return data;
        })
        .finally(() => { this.inflight.delete(key); });
      this.inflight.set(key, pending);
    }
    return { data: await pending, cached: false };
  }
}
