// Pinnacle vs DraftKings, pure math. This replaced a prompt that ordered an LLM to list "steam moves" and "reverse line movement":
// both need an opening line (and, for RLM, public betting splits) that the app never fetched, so every one of them was made up.

export interface BookEvent {
  home_team: string;
  away_team: string;
  bookmakers: Array<{ key: string; markets: Array<{ key: string; outcomes: Array<{ name: string; price: number; point?: number }> }> }>;
}

export interface SharpGap {
  game: string;
  market: string;
  selection: string;
  point?: number;
  softPrice: number;      // American price at DraftKings
  sharpFair: number;      // Pinnacle devigged probability (0-1)
  softFair: number;       // DraftKings devigged probability (0-1)
  gapPts: number;         // sharpFair - softFair, percentage points
  value: number;          // DraftKings decimal price x sharpFair - 1
  minDecimal: number;     // lowest decimal price still 2% above Pinnacle fair
}

export const MIN_GAP_PTS = 3;
export const SHARP_NOTE =
  'Solo precio actual Pinnacle vs DraftKings, misma línea. No hay línea de apertura ni % de apuestas del público, así que no se calculan steam moves ni reverse line movement.';

type Devig = (outcomes: Array<{ name: string; price: number }>) => Map<string, number> | null;

const toDecimalOdds = (american: number): number => (american > 0 ? 1 + american / 100 : 1 + 100 / Math.abs(american));

export function computeSharpGaps(events: BookEvent[], devig: Devig, minGapPts = MIN_GAP_PTS): SharpGap[] {
  return events.flatMap(ev => {
    const sharp = ev.bookmakers.find(b => b.key === 'pinnacle');
    const soft = ev.bookmakers.find(b => b.key === 'draftkings');
    if (!sharp || !soft) return [];
    return sharp.markets.flatMap(market => {
      const softMarket = soft.markets.find(m => m.key === market.key);
      if (!softMarket) return [];
      const sharpFair = devig(market.outcomes);
      const softFair = devig(softMarket.outcomes);
      if (!sharpFair || !softFair) return [];
      return market.outcomes.flatMap(outcome => {
        // another spread number is another bet: only the same line is comparable
        const match = softMarket.outcomes.find(o => o.name === outcome.name && o.point === outcome.point);
        const p = sharpFair.get(outcome.name);
        const q = softFair.get(outcome.name);
        if (!match || p == null || q == null) return [];
        const gapPts = Math.round((p - q) * 1000) / 10;
        if (Math.abs(gapPts) < minGapPts) return [];
        return [{
          game: `${ev.away_team} @ ${ev.home_team}`, market: market.key, selection: outcome.name, point: outcome.point,
          softPrice: match.price, sharpFair: p, softFair: q, gapPts,
          value: toDecimalOdds(match.price) * p - 1, minDecimal: Math.round((1.02 / p) * 100) / 100,
        }];
      });
    });
  });
}

export function formatSharpSignals(gaps: SharpGap[]): string {
  if (!gaps.length) return '';
  const lines = gaps.map(g => {
    const direction = g.gapPts > 0 ? 'SHARP BACKING' : 'SHARP FADING';
    return `${g.game} | ${g.market.toUpperCase()} ${g.selection}: Pinnacle ${(g.sharpFair * 100).toFixed(1)}% vs DK ${(g.softFair * 100).toFixed(1)}% fair → ${direction} ${g.selection} (${g.gapPts > 0 ? '+' : ''}${g.gapPts} pts)`;
  });
  return `SYNTHETIC SHARP SIGNALS (Pinnacle vs DraftKings, devigged fair-prob gap ≥${MIN_GAP_PTS} pts):\n${lines.join('\n')}`;
}

/** Shape the Sharp Scanner page renders. steam_moves and rlm stay empty on purpose: there is no data to compute them from. */
export function sharpScanPayload(sport: string, gaps: SharpGap[]) {
  const plays = gaps.filter(g => g.value > 0).sort((a, b) => b.value - a.value).map(g => ({
    game: g.game,
    bet: `${g.selection}${g.point != null ? ` ${g.point > 0 ? '+' : ''}${g.point}` : ''} (${g.market})`,
    odds: `${g.softPrice > 0 ? '+' : ''}${g.softPrice}`,
    ev: `justo ${(g.sharpFair * 100).toFixed(1)}% · mínimo ${g.minDecimal.toFixed(2)}`,
    why: `DraftKings lo cotiza como ${(g.softFair * 100).toFixed(1)}%; Pinnacle sin margen dice ${(g.sharpFair * 100).toFixed(1)}%.`,
  }));
  return { sport, steam_moves: [] as never[], rlm: [] as never[], best_ev_plays: plays, note: SHARP_NOTE };
}
