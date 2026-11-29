import { useState } from "react";
import { AiNotice } from "@/components/AiNotice";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import {
  Swords, Zap, Target, ChevronRight,
  GitMerge, Star, RefreshCw, Trophy,
  ShieldAlert, Activity, BarChart3, Binary,
  AlertTriangle, TrendingUp, DollarSign, Radar,
  ChevronDown, Users, ListOrdered,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useMutation, useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell, LabelList } from "recharts";
import { DayCard } from "@/components/DayCard";
import { LiveScan } from "@/components/LiveScan";
import { CfbBoard } from "@/components/CfbBoard";

const SPORTS = ["NFL", "CFB", "UCL", "SOCCER", "NBA", "WNBA", "MLB", "NHL", "TENNIS", "F1"];

/* ─── Types matching actual server responses ─── */
interface SGPLeg {
  label: string;
  value: string;
  rationale: string;
  espn_id?: string;
}

interface SwarmAgent {
  primary_single?: string;
  primary_odds?: string;
  bet_structure?: string;       // math-computed
  implied_prob?: number;        // math-computed — the MARKET's devigged prob
  model_prob?: number;          // math-computed — the fitted MODEL's own win/cover prob (distinct from implied_prob; never AI-restated)
  sgp_blueprint?: SGPLeg[];
  omni_report?: string;
  // legacy fields (may still arrive from cache) — display-only, not used for math
  value_gap?: string;
  confidence_score?: number;
}

interface SimHitRate {
  prob: number;
  ci_95: [number, number];
}

interface TeamFitRating {
  eigen_rating?: number;
  attack?: number;
  defense?: number;
}

interface PoissonBoard {
  favorite?: string;
  win_draw_lose?: { win: number; draw: number; lose: number };
  correct_score: { score: string; prob: number }[];
  expected_total_goals?: number;
  totals?: Record<string, { over: number; under: number }>;
  btts?: { yes: number; no: number };
  lambda_source?: string;
  n_sims?: number;
  sim_1x2?: { home?: SimHitRate; draw?: SimHitRate; away?: SimHitRate };
  sim_over_2_5?: SimHitRate;
  sim_btts_yes?: SimHitRate;
  correlated?: Record<string, SimHitRate>;
  ratings?: { home?: TeamFitRating | null; away?: TeamFitRating | null;
              home_team?: string; away_team?: string; league?: string };
}

interface PickGrade {
  grade: "LOCK" | "PICK" | "LEAN";
  win_prob: number;
  market: string;
  side: string;
}

interface ContextTeamStats {
  team: string;
  matched: string | null;
  league: string | null;
  ats: {
    games?: number;
    ats_hit_rate?: number | null;
    home_ats_hit_rate?: number | null;
    away_ats_hit_rate?: number | null;
    total_over_hit_rate?: number | null;
  } | null;
  // null = league has NO injury feed. Absence is not a clean bill of health.
  injuries: Array<{ name?: string; position?: string; injury?: string; status?: string }> | null;
  injuries_covered?: boolean;
  note?: string | null;
}

// One priced market: the probability THE PICK lands, and the price it needs.
interface LadderRow {
  market: string;
  win_prob: number;
  verdict: "STRONG" | "PLAYABLE" | "THIN" | "LOTTERY";
  min_odds?: number | null;
  note?: string;
}

interface ClubSide {
  team: string;
  form?: string;                 // e.g. "LLWWDW", most recent last
  streak?: string | null;
  season?: { n?: number; w?: number; d?: number; l?: number; ppg?: number;
             gf_pg?: number; ga_pg?: number };
  home?: { ppg?: number; n?: number };
  away?: { ppg?: number; n?: number };
  btts_rate?: number;
  over_2_5_rate?: number;
  clean_sheet_rate?: number;
  last_result_date?: string;
}

interface ClubProfile {
  home?: ClubSide;
  away?: ClubSide;
  h2h?: { n: number; home_wins: number; draws: number; away_wins: number;
          avg_goals: number };
  note?: string;
}

interface MarketContextPayload {
  home?: ContextTeamStats;
  away?: ContextTeamStats;
  sharp_moves?: {
    count?: number;
    moves?: Array<{ player?: string; market?: string; line?: number;
                    pinnacle_over_move_pct?: number | null }> | null;
    note?: string | null;
  } | null;
}

interface AnalyzeResult {
  quant?: SwarmAgent;
  simulation?: SwarmAgent;
  poisson?: PoissonBoard;
  pick_grade?: PickGrade;
  market_context?: MarketContextPayload;
  simulated_ladder?: LadderRow[];
  most_likely_pick?: LadderRow & { rule?: string };
  model_gate?: { standalone_allowed: boolean; reason?: string } | null;
  model_skill?: {
    league?: string; accuracy?: number; baseline?: number;
    n_games?: number; skill_demonstrated?: boolean; warning?: string | null;
  } | null;
  club_profile?: ClubProfile | null;
  primary_single?: string;
  primary_odds?: string;
  bet_structure?: string;       // math-computed
  implied_prob?: number;        // math-computed — the MARKET's devigged prob
  model_prob?: number;          // math-computed — the fitted MODEL's own win/cover prob
  sgp_blueprint?: SGPLeg[];
  omni_report?: string;
  swarm_report?: {
    quant?: SwarmAgent;
    simulation?: SwarmAgent;
    audit_verdict?: string;
  };
  hash?: string;
  timestamp?: string;
}

interface ProphetResult {
  ai_notice?: string;
  selection: string;
  odds: string;
  game_name: string;
  recommended_unit: string;
  logic_bullets: string[];
  correlated_insight?: string;
  // Math-computed server fields — never hallucinated
  implied_prob: number | null;
  devigged_prob: number | null;
  payout_100: number | null;
  edge_pct: number | null;
  bet_structure: string | null;
  upset_alert?: string | null;
  hash?: string;
  // legacy fields (may still arrive from cache)
  value_gap?: string;
  win_prob?: number | null;
  kelly_stake?: string;
}

// Shape returned by the 32-book line shopper. The old two-book (Pinnacle vs
// DK/FD) shape is gone: consensus is now the median fair price across every
// book that prices the market, which is why `pinnacle_odds` and friends no
// longer exist. Prices here are DECIMAL, not American.
interface LineGap {
  game: string;
  subject: string;            // team/player the line is on
  team?: string;
  market: string;
  line?: number;
  side?: string;              // over / under / the side taken
  best_book: string;
  best_price: number;         // decimal
  consensus_fair_prob: number;
  consensus_fair_price: number;
  edge_prob_points: number;   // best price vs consensus, in probability points
  books_compared: number;
  min_odds?: number;          // Stake floor — do not bet below this
  why: string;
  signal?: string;
}
interface LineGapsResult {
  gaps: LineGap[];
  scanned: number;
  compared?: number;   // markets priced by at least two books
  best_gap?: number;
  sport?: string;
  source?: string;
  note?: string;
  computed_at?: string;
}

/* ─── Lock tier config ─── */
const LOCK_TIERS = [
  { min: 72, label: "HAMMER",       color: "#C8860A", glow: "rgba(200,134,10,0.45)"  },
  { min: 65, label: "STRONG VALUE", color: "#22c55e", glow: "rgba(34,197,94,0.4)"   },
  { min: 55, label: "MODERATE",     color: "#3b82f6", glow: "rgba(59,130,246,0.4)"  },
  { min:  0, label: "SPECULATIVE",  color: "#f59e0b", glow: "rgba(245,158,11,0.35)" },
] as const;

function getTier(pct: number) {
  return LOCK_TIERS.find(t => pct >= t.min) ?? LOCK_TIERS[LOCK_TIERS.length - 1];
}

/* ─── Bet Structure Badge ─── */
const BET_STRUCTURE_CONFIG: Record<string, { label: string; sublabel: string; color: string; bg: string; border: string }> = {
  'SINGLE':            { label: 'SINGLE',          sublabel: 'Plus-money · take standalone',    color: '#22c55e', bg: 'rgba(34,197,94,0.08)',   border: 'rgba(34,197,94,0.25)'  },
  'SINGLE + PARLAY':   { label: 'SINGLE + PARLAY',  sublabel: 'Good both ways · sweet spot',     color: '#C8860A', bg: 'rgba(200,134,10,0.08)',  border: 'rgba(200,134,10,0.28)' },
  'PARLAY PREFERRED':  { label: 'PARLAY PREFERRED', sublabel: 'Better in a parlay · can single', color: '#3b82f6', bg: 'rgba(59,130,246,0.08)',  border: 'rgba(59,130,246,0.25)' },
  'PARLAY ONLY':       { label: 'PARLAY ONLY',      sublabel: 'Heavy fav · bad single juice',    color: '#a855f7', bg: 'rgba(168,85,247,0.08)',  border: 'rgba(168,85,247,0.25)' },
};

function BetStructureBadge({ structure }: { structure?: string | null }) {
  if (!structure) return null;
  const cfg = BET_STRUCTURE_CONFIG[structure] ?? BET_STRUCTURE_CONFIG['SINGLE + PARLAY'];
  return (
    <div
      className="inline-flex flex-col gap-0.5 px-3 py-1.5 rounded-lg"
      style={{ background: cfg.bg, border: `1px solid ${cfg.border}` }}
    >
      <span className="text-[11px] font-black uppercase tracking-[0.18em]" style={{ color: cfg.color }}>
        {cfg.label}
      </span>
      <span className="text-[11px] font-mono text-muted-foreground">{cfg.sublabel}</span>
    </div>
  );
}

/* ─── Lock Meter — driven by math-computed impliedProb only ─── */
function LockMeter({
  impliedProb, edgePct, modelProb,
}: {
  impliedProb?: number | null;
  edgePct?: number | null;
  // modelProb is the fitted model's OWN win/cover prob — math-computed
  // server-side (XGBoost margin / tennis logistic), never AI-restated text.
  // Kept as a SEPARATE field from impliedProb (which still drives the tier/
  // bar below) so the two numbers can't be read as complementary sides of
  // the same bet — they're two different sources estimating the same side.
  modelProb?: number | null;
}) {
  if (impliedProb == null) return null;
  // Use market implied prob as the meter source of truth
  const pct = Math.min(99, Math.max(1, Math.round(impliedProb)));
  const tier = getTier(pct);

  return (
    <div className="space-y-2.5">
      {/* Tier label row */}
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-black uppercase tracking-[0.25em] text-muted-foreground">
          Market Confidence
        </span>
        <span
          className="text-[11px] font-black uppercase tracking-widest px-2 py-0.5 rounded"
          style={{ color: tier.color, background: `${tier.color}18`, border: `1px solid ${tier.color}35` }}
        >
          {tier.label}
        </span>
      </div>

      {/* Bar */}
      <div className="relative h-3 rounded-full bg-white/5 overflow-hidden border border-white/5">
        <div
          className="h-full rounded-full transition-all duration-1000 ease-out"
          style={{
            width: `${pct}%`,
            background: tier.color,
            boxShadow: `0 0 14px ${tier.glow}`,
          }}
        />
      </div>

      {/* Probability row */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xl font-black tabular-nums" style={{ color: tier.color }}>
            {pct}%
          </span>
          <span className="text-[11px] font-mono text-muted-foreground uppercase">mkt prob</span>
        </div>
        <div className="flex items-center gap-3">
          {edgePct != null && (
            <span
              className="text-[11px] font-black font-mono px-1.5 py-0.5 rounded"
              style={{
                color: edgePct > 0 ? "#22c55e" : "#f87171",
                background: edgePct > 0 ? "rgba(34,197,94,0.1)" : "rgba(248,113,113,0.1)",
              }}
            >
              EDGE {edgePct > 0 ? "+" : ""}{edgePct.toFixed(1)}%
            </span>
          )}
        </div>
      </div>

      {/* Model's own probability — separate source, not the market's number */}
      {modelProb != null && (
        <div className="flex items-center justify-between pt-0.5">
          <div className="flex items-center gap-2">
            <span
              className="text-sm font-black tabular-nums"
              style={{ color: modelProb > pct ? "#22c55e" : modelProb < pct ? "#f87171" : undefined }}
            >
              {Math.round(modelProb)}%
            </span>
            <span className="text-[11px] font-mono text-muted-foreground uppercase">model prob</span>
          </div>
          <span className="text-[11px] font-mono text-muted-foreground/60 italic">
            fitted model's own estimate, not the market's
          </span>
        </div>
      )}
    </div>
  );
}


/* ─── Payout Calculator ─── */
function WagerCalculator({ odds, payout100 }: { odds: string; payout100?: number | null }) {
  const [stake, setStake] = useState(100);

  // Parse American odds from string like "-115" or "+130"
  const oddsNum = parseInt(odds.replace(/[^-\d]/g, ""), 10);
  // American odds are never inside (-100,+100): "1.85" (decimal) strips to 185 and would read as +185
  if (isNaN(oddsNum) || Math.abs(oddsNum) < 100) return null;

  const dec = oddsNum > 0 ? oddsNum / 100 + 1 : 100 / Math.abs(oddsNum) + 1;
  const profit  = stake * (dec - 1);
  const total   = stake * dec;
  const breakEven = oddsNum > 0
    ? (100 / (oddsNum + 100)) * 100
    : (Math.abs(oddsNum) / (Math.abs(oddsNum) + 100)) * 100;

  const profitDisplay = profit >= 1000
    ? `$${(profit / 1000).toFixed(1)}k`
    : `$${profit.toFixed(0)}`;
  const totalDisplay = total >= 1000
    ? `$${(total / 1000).toFixed(1)}k`
    : `$${total.toFixed(0)}`;

  return (
    <div className="p-4 rounded-xl bg-white/[0.025] border border-white/[0.06] space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-black uppercase tracking-[0.25em] text-muted-foreground">
          <DollarSign className="w-3 h-3" /> Payout Calculator
        </div>
        {payout100 != null && (
          <span className="text-[11px] font-mono text-muted-foreground">
            Per $100: +${payout100.toFixed(0)} net
          </span>
        )}
      </div>

      {/* Stake input */}
      <div className="flex items-center gap-2">
        <span className="text-muted-foreground font-black text-sm">$</span>
        <input
          type="number"
          min={1}
          value={stake}
          onChange={(e) => setStake(Math.max(1, Number(e.target.value)))}
          className="w-28 bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-sm font-black text-right focus:outline-none focus:border-primary/50 focus:bg-white/8 transition-colors"
        />
        <span className="text-[11px] text-muted-foreground font-mono">wager</span>
      </div>

      {/* Output grid */}
      <div className="grid grid-cols-3 gap-2">
        <div className="text-center p-2.5 rounded-lg bg-emerald-500/5 border border-emerald-500/15">
          <div className="text-xl font-black text-emerald-400">{profitDisplay}</div>
          <div className="text-[11px] font-mono text-muted-foreground uppercase mt-0.5">Net Win</div>
        </div>
        <div className="text-center p-2.5 rounded-lg bg-primary/5 border border-primary/15">
          <div className="text-xl font-black text-primary">{totalDisplay}</div>
          <div className="text-[11px] font-mono text-muted-foreground uppercase mt-0.5">Return</div>
        </div>
        <div className="text-center p-2.5 rounded-lg bg-white/[0.025] border border-white/[0.06]">
          <div className="text-xl font-black">{breakEven.toFixed(1)}%</div>
          <div className="text-[11px] font-mono text-muted-foreground uppercase mt-0.5">Break-even</div>
        </div>
      </div>
    </div>
  );
}

/* ─── Sharp Panel — pure math, no AI ─── */
/* ─── Poisson distribution chart — real model output, no AI numbers ───
   Ochre = the model's most likely scores; W/D/L strip devigged from the 1X2. */
const OCHRE = "#C8860A";

/* ─── External cited stats: Linemate form/injuries + Insider sharp money ─── */
/* Deliberately rendered as DATA, not folded into the narrative: these are real
   settled records and real line movement, and the reader should be able to see
   the number and its source rather than trust a paraphrase. Secondary to the
   bet itself, so it recedes — small type, muted, ochre only on the live signal. */

const OUT_STATUS = /\b(IL|IR)\b|^(OUT|INACTIVE|SUSPEN)/i;

function pctOrNA(v?: number | null) {
  return v == null ? "n/a" : `${Math.round(v * 100)}%`;
}

function TeamForm({ t }: { t?: ContextTeamStats }) {
  if (!t?.matched) return null;
  const a = t.ats ?? {};
  const hasRecord = [a.ats_hit_rate, a.home_ats_hit_rate, a.total_over_hit_rate]
    .some((v) => v != null);
  if (!hasRecord && t.injuries == null) return null;

  const out = (t.injuries ?? []).filter((i) => OUT_STATUS.test(i.status ?? ""));

  return (
    <div className="space-y-1.5">
      <div className="text-[11px] font-bold uppercase tracking-wider text-[#F5F0E8]">
        {t.team}
      </div>
      {hasRecord ? (
        <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
          <span>ATS <b className="text-[#F5F0E8]">{pctOrNA(a.ats_hit_rate)}</b></span>
          <span>home <b className="text-[#F5F0E8]">{pctOrNA(a.home_ats_hit_rate)}</b></span>
          <span>over <b className="text-[#F5F0E8]">{pctOrNA(a.total_over_hit_rate)}</b></span>
          {a.games ? <span className="opacity-60">{a.games}g</span> : null}
        </div>
      ) : (
        <div className="text-[11px] text-muted-foreground opacity-70">
          no settled record yet this season
        </div>
      )}
      {t.injuries == null ? (
        <div className="text-[11px] text-muted-foreground opacity-70">
          no injury feed for this league — absence is not a clean bill of health
        </div>
      ) : out.length ? (
        <div className="text-[11px] leading-relaxed text-muted-foreground">
          <span className="font-bold text-[#F5F0E8]">OUT </span>
          {out.slice(0, 6).map((i, n) => (
            <span key={n}>
              {n > 0 && ", "}
              {i.name}
              {i.position ? ` (${i.position})` : ""}
              {i.status ? <span className="opacity-60"> {i.status}</span> : null}
            </span>
          ))}
          {out.length > 6 && <span className="opacity-60"> +{out.length - 6} more</span>}
        </div>
      ) : (
        <div className="text-[11px] text-muted-foreground opacity-70">none ruled out</div>
      )}
    </div>
  );
}

/* ─── Win-probability ladder: every market the model priced, ranked ─── */
/* The bet is the row, so the bar IS the information — length is how often the
   pick lands. Ochre marks the most likely pick; everything else recedes.
   min_odds is the actionable half: below it the row is not a bet. */

const VERDICT_TONE: Record<string, string> = {
  STRONG: "#7FA05A",
  PLAYABLE: OCHRE,
  THIN: "#B5651D",
  LOTTERY: "#8F3A2F",
};

function LadderBars({ rows, best }: { rows: LadderRow[]; best?: string }) {
  if (!rows?.length) return null;
  const top = rows.slice(0, 10);
  return (
    <div className="space-y-1.5">
      {top.map((r) => {
        const pct = Math.round(r.win_prob * 1000) / 10;
        const isBest = r.market === best;
        return (
          <div key={r.market} className="flex items-center gap-2.5">
            <span
              className={cn("w-40 shrink-0 truncate text-[11px]",
                isBest ? "font-bold text-[#F5F0E8]" : "text-muted-foreground")}
              title={r.market}
            >
              {r.market}
            </span>
            <div className="relative h-4 flex-1 bg-white/[0.04]">
              <div
                className="absolute inset-y-0 left-0"
                style={{
                  width: `${Math.max(pct, 1.5)}%`,
                  background: isBest ? OCHRE : VERDICT_TONE[r.verdict] ?? "#6b6b6b",
                  opacity: isBest ? 1 : 0.55,
                }}
              />
            </div>
            <span className="w-12 shrink-0 text-right font-mono text-[11px] tabular-nums text-[#F5F0E8]">
              {pct.toFixed(1)}%
            </span>
            <span className="w-16 shrink-0 text-right font-mono text-[11px] tabular-nums text-muted-foreground">
              {r.min_odds != null ? `≥${r.min_odds.toFixed(2)}` : "—"}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function WinLadderCard({
  rows, best, skill, gate,
}: {
  rows: LadderRow[];
  best?: LadderRow & { rule?: string };
  skill?: AnalyzeResult["model_skill"];
  gate?: AnalyzeResult["model_gate"];
}) {
  if (!rows?.length) return null;
  const blocked = gate?.standalone_allowed === false;
  return (
    <Card className="border-white/5 bg-[#1A1A1A]">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-black uppercase tracking-widest">
          <Target className="w-4 h-4" style={{ color: OCHRE }} />
          Win Probability by Market
          <span className="ml-auto text-[11px] font-mono normal-case tracking-normal text-muted-foreground">
            P(the pick lands) · min price
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {blocked && (
          <div className="border-l-2 pl-3 text-[11px] leading-relaxed text-[#C87A2E]">
            <b>Rule 30 — model loses to the market.</b>{" "}
            {gate?.reason ?? "measured against real prices and lost"} — numbers
            below are for comparison only, no pick is recommended.
          </div>
        )}
        {best && (
          <div className="border-l-2 pl-3" style={{ borderColor: OCHRE }}>
            <div className="text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
              Most likely pick
            </div>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
              <span className="text-base font-bold text-[#F5F0E8]">{best.market}</span>
              <span className="font-mono text-base tabular-nums" style={{ color: OCHRE }}>
                {(best.win_prob * 100).toFixed(1)}%
              </span>
              <Badge variant="outline" className="border-white/15 text-[11px] uppercase">
                {best.verdict}
              </Badge>
              {best.min_odds != null && (
                <span className="font-mono text-[11px] text-muted-foreground">
                  bet only at ≥{best.min_odds.toFixed(2)}
                </span>
              )}
            </div>
          </div>
        )}

        <LadderBars rows={rows} best={best?.market} />

        {/* A league where the model has NOT been shown to beat picking home is
            the single most important caveat on the whole card. */}
        {skill?.league && (
          <div
            className={cn("border-t border-white/5 pt-3 text-[11px] leading-relaxed",
              skill.skill_demonstrated ? "text-muted-foreground" : "text-[#C87A2E]")}
          >
            {skill.skill_demonstrated ? (
              <>
                Model measured in <b className="text-[#F5F0E8]">{skill.league}</b>:{" "}
                {((skill.accuracy ?? 0) * 100).toFixed(1)}% vs{" "}
                {((skill.baseline ?? 0) * 100).toFixed(1)}% always-home, n={skill.n_games}.
              </>
            ) : (
              <>
                <b>No demonstrated skill in {skill.league}</b> —{" "}
                {((skill.accuracy ?? 0) * 100).toFixed(1)}% vs{" "}
                {((skill.baseline ?? 0) * 100).toFixed(1)}% always-home over {skill.n_games}{" "}
                games. Do not lead a ticket with a model side here.
              </>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/* ─── Both-sides club form (rule 13) — counted results, never model output ─── */

function FormRun({ run }: { run?: string }) {
  if (!run) return null;
  const tone: Record<string, string> = { W: "#7FA05A", D: "#8A8175", L: "#8F3A2F" };
  return (
    <span className="inline-flex gap-0.5">
      {run.split("").map((c, i) => (
        <span
          key={i}
          className="inline-flex h-4 w-4 items-center justify-center text-[11px] font-bold text-[#141312]"
          style={{ background: tone[c] ?? "#8A8175" }}
          title={c === "W" ? "Win" : c === "D" ? "Draw" : "Loss"}
        >
          {c}
        </span>
      ))}
    </span>
  );
}

function ClubSideBlock({ s }: { s?: ClubSide }) {
  if (!s) return null;
  const sea = s.season ?? {};
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[#F5F0E8]">
          {s.team}
        </span>
        <FormRun run={s.form} />
        {s.streak && (
          <span className="font-mono text-[11px] text-muted-foreground">{s.streak}</span>
        )}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
        <span>{sea.w}-{sea.d}-{sea.l} <span className="opacity-60">({sea.n}g)</span></span>
        <span>PPG <b className="text-[#F5F0E8]">{sea.ppg}</b></span>
        <span>GF <b className="text-[#F5F0E8]">{sea.gf_pg}</b></span>
        <span>GA <b className="text-[#F5F0E8]">{sea.ga_pg}</b></span>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
        <span>home PPG <b className="text-[#F5F0E8]">{s.home?.ppg ?? "n/a"}</b></span>
        <span>away PPG <b className="text-[#F5F0E8]">{s.away?.ppg ?? "n/a"}</b></span>
        {s.btts_rate != null && <span>BTTS {Math.round(s.btts_rate * 100)}%</span>}
        {s.over_2_5_rate != null && <span>O2.5 {Math.round(s.over_2_5_rate * 100)}%</span>}
        {s.clean_sheet_rate != null && <span>CS {Math.round(s.clean_sheet_rate * 100)}%</span>}
      </div>
    </div>
  );
}

function ClubFormCard({ p }: { p: ClubProfile }) {
  if (!p?.home && !p?.away) return null;
  return (
    <Card className="border-white/5 bg-[#1A1A1A]">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-black uppercase tracking-widest">
          <BarChart3 className="w-4 h-4" style={{ color: OCHRE }} />
          Form &amp; Head to Head
          <span className="ml-auto text-[11px] font-mono normal-case tracking-normal text-muted-foreground">
            counted results
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <ClubSideBlock s={p.home} />
          <ClubSideBlock s={p.away} />
        </div>
        {p.h2h && (
          <div className="border-t border-white/5 pt-3 text-[11px] text-muted-foreground">
            <span className="font-bold uppercase tracking-wider">H2H </span>
            last {p.h2h.n}: {p.h2h.home_wins}W&ndash;{p.h2h.draws}D&ndash;{p.h2h.away_wins}L
            <span className="ml-2 opacity-70">avg {p.h2h.avg_goals} goals</span>
          </div>
        )}
        {p.note && (
          <p className="text-[11px] leading-relaxed text-[#C87A2E]">{p.note}</p>
        )}
      </CardContent>
    </Card>
  );
}

function MarketContextCard({ ctx }: { ctx: MarketContextPayload }) {
  const moves = (ctx.sharp_moves?.moves ?? []).slice(0, 6);
  const home = <TeamForm t={ctx.home} />;
  const away = <TeamForm t={ctx.away} />;
  if (!home && !away && !moves.length) return null;

  return (
    <Card className="border-white/5 bg-[#1A1A1A]">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-black uppercase tracking-widest">
          <Activity className="w-4 h-4" style={{ color: OCHRE }} />
          External Form &amp; Sharp Money
          <span className="ml-auto text-[11px] font-mono normal-case tracking-normal text-muted-foreground">
            cited stats · not model output
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {(home || away) && (
          <div className="grid gap-4 sm:grid-cols-2">
            {home}
            {away}
          </div>
        )}

        {moves.length > 0 && (
          <div className="space-y-1.5 border-t border-white/5 pt-3">
            <div className="text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
              Pinnacle move since open
              <span className="ml-2 font-normal normal-case opacity-70">
                negative = money came in on that side
              </span>
            </div>
            {moves.map((m, n) => {
              const pctMove = m.pinnacle_over_move_pct;
              const steam = pctMove != null && pctMove < 0;
              return (
                <div key={n} className="flex items-baseline gap-2 text-[11px]">
                  <span className="min-w-0 flex-1 truncate text-[#F5F0E8]">
                    {m.player}
                    <span className="ml-1.5 opacity-60">
                      {String(m.market ?? "").toLowerCase().replace(/_/g, " ")} {m.line}
                    </span>
                  </span>
                  <span
                    className="font-mono font-bold tabular-nums"
                    style={{ color: steam ? OCHRE : "#6b6b6b" }}
                  >
                    {pctMove != null ? `${pctMove > 0 ? "+" : ""}${pctMove}%` : "n/a"}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        <p className="text-[11px] leading-relaxed text-muted-foreground opacity-60">
          Linemate (settled ATS / injuries) · Betting Insider (Pinnacle open→now).
          Context only — a trend still has to clear the value gate and never
          overrides the model.
        </p>
      </CardContent>
    </Card>
  );
}

function PoissonChart({ poisson }: { poisson: PoissonBoard }) {
  if (!poisson.correct_score?.length) return null;
  const data = poisson.correct_score.map((c) => ({
    score: c.score,
    pct: Math.round(c.prob * 1000) / 10,
  }));
  const maxPct = Math.max(...data.map((d) => d.pct));
  const wdl = poisson.win_draw_lose;
  const ou = poisson.totals?.["2.5"];
  const src = poisson.n_sims
    ? `Monte Carlo n=${poisson.n_sims.toLocaleString()}`
    : "closed-form matrix";

  return (
    <Card className="border-white/5 bg-[#1A1A1A]">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-black uppercase tracking-widest">
          <Binary className="w-4 h-4" style={{ color: OCHRE }} />
          Poisson Score Engine
          <span className="ml-auto text-[11px] font-mono normal-case tracking-normal text-muted-foreground">
            Dixon-Coles · {src}
            {poisson.lambda_source ? ` · λ ${poisson.lambda_source}` : ""}
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 18, right: 8, left: -22, bottom: 0 }}>
              <XAxis dataKey="score" tick={{ fill: "#F5F0E8", fontSize: 11, fontWeight: 700 }}
                     axisLine={{ stroke: "#2C2C2C" }} tickLine={false} />
              <YAxis tick={{ fill: "#6b6b6b", fontSize: 9 }} axisLine={false} tickLine={false}
                     unit="%" />
              <Bar dataKey="pct" radius={[2, 2, 0, 0]} isAnimationActive={false}>
                <LabelList dataKey="pct" position="top"
                           style={{ fill: "#F5F0E8", fontSize: 10, fontWeight: 800 }}
                           formatter={(v) => `${String(v)}%`} />
                {data.map((d) => (
                  <Cell key={d.score} fill={d.pct === maxPct ? OCHRE : "#2C2C2C"}
                        stroke={d.pct === maxPct ? OCHRE : "#3a3a3a"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {wdl && (
          <div className="space-y-1.5">
            <div className="flex h-3 w-full overflow-hidden rounded-sm border border-white/10">
              <div style={{ width: `${wdl.win * 100}%`, background: OCHRE }} />
              <div style={{ width: `${wdl.draw * 100}%`, background: "#5a5a5a" }} />
              <div style={{ width: `${wdl.lose * 100}%`, background: "#2C2C2C" }} />
            </div>
            <div className="flex justify-between text-[11px] font-black uppercase tracking-widest">
              <span style={{ color: OCHRE }}>
                {poisson.favorite ?? "Fav"} {(wdl.win * 100).toFixed(0)}%
              </span>
              <span className="text-muted-foreground">Draw {(wdl.draw * 100).toFixed(0)}%</span>
              <span className="text-muted-foreground">Other {(wdl.lose * 100).toFixed(0)}%</span>
            </div>
          </div>
        )}

        <div className="flex flex-wrap gap-x-5 gap-y-1 text-[11px] font-mono text-muted-foreground">
          {poisson.expected_total_goals != null && (
            <span>xG total <b className="text-foreground">{poisson.expected_total_goals.toFixed(2)}</b></span>
          )}
          {ou && (
            <span>O/U 2.5 <b className="text-foreground">{(ou.over * 100).toFixed(0)}% / {(ou.under * 100).toFixed(0)}%</b></span>
          )}
          {poisson.btts && (
            <span>BTTS <b className="text-foreground">{(poisson.btts.yes * 100).toFixed(0)}% yes</b></span>
          )}
        </div>

        {/* Monte Carlo cross-check — Wilson 95% CI = the binomial honesty bar */}
        {(poisson.sim_1x2?.home || poisson.sim_over_2_5) && (
          <div className="border-t border-white/5 pt-3 space-y-1">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground">
              Monte Carlo cross-check (95% CI)
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-[11px] font-mono text-muted-foreground">
              {poisson.sim_1x2?.home && <SimStat label="Fav win" s={poisson.sim_1x2.home} />}
              {poisson.sim_over_2_5 && <SimStat label="Over 2.5" s={poisson.sim_over_2_5} />}
              {poisson.sim_btts_yes && <SimStat label="BTTS yes" s={poisson.sim_btts_yes} />}
            </div>
          </div>
        )}

        {/* Correlated SGP combos — jointly simulated, NOT multiplied marginals */}
        {poisson.correlated && Object.keys(poisson.correlated).length > 0 && (
          <div className="border-t border-white/5 pt-3 space-y-1">
            <div className="text-[11px] font-black uppercase tracking-widest" style={{ color: OCHRE }}>
              Correlated SGP (joint simulation)
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-[11px] font-mono text-muted-foreground">
              {Object.entries(poisson.correlated).map(([k, s]) => (
                <SimStat key={k} label={k.replace(/_/g, " ").replace(/and/g, "+")} s={s} />
              ))}
            </div>
          </div>
        )}

        {/* Data-fit strength — Keener eigenvector + Poisson-regression coefficients */}
        {(poisson.ratings?.home || poisson.ratings?.away) && (
          <div className="border-t border-white/5 pt-3 space-y-1">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground">
              Model strength — eigenvector + regression fit
              {poisson.ratings.league ? ` (${poisson.ratings.league})` : ""}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1 text-[11px] font-mono text-muted-foreground">
              <FitLine team={poisson.ratings.home_team} fit={poisson.ratings.home} />
              <FitLine team={poisson.ratings.away_team} fit={poisson.ratings.away} />
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/* Math grade on the model's primary pick — LOCK anchors, PICK rides, LEAN warns. */
function GradeBadge({ g }: { g: PickGrade }) {
  const style =
    g.grade === "LOCK" ? { background: `${OCHRE}22`, color: OCHRE, border: `1px solid ${OCHRE}55` } :
    g.grade === "PICK" ? { background: "#ffffff0d", color: "#F5F0E8", border: "1px solid #ffffff22" } :
                         { background: "#b4530915", color: "#e8955f", border: "1px solid #b4530966" };
  return (
    <span className="text-[11px] font-black uppercase tracking-widest px-2 py-1 rounded" style={style}>
      {g.grade} · {(g.win_prob * 100).toFixed(0)}%
    </span>
  );
}

function SimStat({ label, s }: { label: string; s: SimHitRate }) {
  return (
    <span>
      {label}{" "}
      <b className="text-foreground">{(s.prob * 100).toFixed(1)}%</b>
      <span className="opacity-60"> [{(s.ci_95[0] * 100).toFixed(1)}–{(s.ci_95[1] * 100).toFixed(1)}]</span>
    </span>
  );
}

function FitLine({ team, fit }: { team?: string; fit?: TeamFitRating | null }) {
  if (!fit) return null;
  return (
    <span>
      <b className="text-foreground">{team ?? "?"}</b>
      {fit.eigen_rating != null && <> · eigen {fit.eigen_rating.toFixed(4)}</>}
      {fit.attack != null && <> · atk {fit.attack.toFixed(2)}</>}
      {fit.defense != null && <> · def {fit.defense.toFixed(2)}</>}
    </span>
  );
}

function SharpPanel({ sport }: { sport: string }) {
  const { data, isLoading, refetch } = useQuery<LineGapsResult>({
    queryKey: ["line-gaps", sport],
    queryFn: async () => {
      const res = await fetch(`/api/line-gaps?sport=${sport}`);
      if (!res.ok) throw new Error("Line gaps unavailable");
      return res.json();
    },
    staleTime: 5 * 60 * 1000, // 5 min
    retry: 1,
  });

  // Game ids arrive as YYYYMMDD-AAA-BBB, so the date comes from the id rather
  // than a timestamp the feed no longer sends. Anything else renders as blank
  // instead of "Invalid Date".
  const formatGameDate = (id: string) => {
    const m = /^(\d{4})(\d{2})(\d{2})/.exec(id ?? "");
    if (!m) return "";
    const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
    return isNaN(d.getTime())
      ? ""
      : d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  };

  const dec = (n?: number) => (typeof n === "number" && isFinite(n) ? n.toFixed(2) : "—");
  const pct = (n?: number) =>
    typeof n === "number" && isFinite(n) ? `${(n * 100).toFixed(1)}%` : "—";

  return (
    <Card className="glass-card overflow-hidden border border-[#C8860A]/20">
      <CardHeader className="px-5 py-3 border-b border-[#C8860A]/15 bg-[#C8860A]/5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Radar className="w-3.5 h-3.5 text-[#C8860A]" />
            <span className="text-[11px] font-black uppercase tracking-[0.25em] text-[#C8860A]">
              Sharp Scanner — Pure Math
            </span>
            <span className="text-[11px] font-mono text-muted-foreground">
              32 books · median devig · no AI
            </span>
          </div>
          <div className="flex items-center gap-2">
            {data && (
              <span className="text-[11px] font-mono text-muted-foreground">
                {data.scanned} scanned · {data.compared ?? 0} priced by 2+ books
              </span>
            )}
            <button
              onClick={() => refetch()}
              className="p-1 rounded hover:bg-white/5 transition-colors"
              title="Refresh"
            >
              <RefreshCw className={cn("w-3 h-3 text-muted-foreground", isLoading && "animate-spin")} />
            </button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="p-0">
        {isLoading && (
          <div className="flex items-center justify-center gap-2 py-6 text-xs text-muted-foreground">
            <RefreshCw className="w-3 h-3 animate-spin" />
            Fetching live odds...
          </div>
        )}

        {!isLoading && (!data?.gaps?.length) && (
          <div className="py-6 text-center text-[11px] text-muted-foreground font-mono">
            {data
              ? (data.compared
                  ? `${data.compared} markets priced by 2+ books, none off consensus by 3+ pts. Nothing mispriced right now — that is a result, not a failure.`
                  : `Scanned ${data.scanned ?? 0} markets; none had two books to compare. No consensus, no signal.`)
              : "Feed unavailable"}
          </div>
        )}

        {data?.gaps?.map((gap, i) => {
          const isStrong = (gap.edge_prob_points ?? 0) >= 8;
          const accentColor = isStrong ? "#C8860A" : "#22c55e";
          const when = formatGameDate(gap.game);
          return (
            <div
              key={i}
              className={cn(
                "px-5 py-3 border-b border-white/[0.04] last:border-0 hover:bg-white/[0.02] transition-colors",
                isStrong && "bg-[#C8860A]/[0.03]"
              )}
            >
              {/* Subject + when */}
              <div className="flex items-start justify-between gap-2 mb-1.5">
                <div>
                  <span className="text-[11px] font-bold">{gap.subject || gap.game}</span>
                  {when && (
                    <span className="text-[11px] font-mono text-muted-foreground ml-2">{when}</span>
                  )}
                </div>
                <span
                  className="text-[11px] font-black uppercase px-1.5 py-0.5 rounded shrink-0"
                  style={{
                    color: accentColor,
                    background: `${accentColor}18`,
                    border: `1px solid ${accentColor}35`,
                  }}
                >
                  {isStrong ? "STRONG" : "SHARP"}
                </span>
              </div>

              {/* Market */}
              <div className="text-[11px] text-muted-foreground font-mono mb-2">
                {gap.market?.toUpperCase()}
                {gap.side ? ` · ${gap.side.toUpperCase()}` : ""}
                {typeof gap.line === "number" ? ` ${gap.line}` : ""}
              </div>

              {/* Consensus -> best price */}
              <div className="flex items-center gap-4 flex-wrap">
                <div>
                  <div className="text-[11px] font-mono text-muted-foreground uppercase">
                    Consensus ({gap.books_compared} books)
                  </div>
                  <div className="text-sm font-black tabular-nums">{dec(gap.consensus_fair_price)}</div>
                  <div className="text-[11px] font-mono text-muted-foreground">
                    {pct(gap.consensus_fair_prob)} fair
                  </div>
                </div>
                <div className="flex flex-col items-center gap-0.5 px-2">
                  <ChevronRight className="w-3 h-3 text-muted-foreground/50" />
                  <span className="text-[11px] font-black tabular-nums" style={{ color: accentColor }}>
                    +{(gap.edge_prob_points ?? 0).toFixed(1)}pts
                  </span>
                </div>
                <div>
                  <div className="text-[11px] font-mono text-muted-foreground uppercase">
                    {gap.best_book}
                  </div>
                  <div className="text-sm font-black tabular-nums" style={{ color: accentColor }}>
                    {dec(gap.best_price)}
                  </div>
                  <div className="text-[11px] font-mono text-muted-foreground">best price</div>
                </div>
                {typeof gap.min_odds === "number" && (
                  <div className="ml-auto text-right">
                    <div className="text-[11px] font-mono text-muted-foreground uppercase">
                      Stake floor
                    </div>
                    <div className="text-[11px] font-black" style={{ color: accentColor }}>
                      {dec(gap.min_odds)}
                    </div>
                    <div className="text-[11px] font-mono text-muted-foreground">
                      don&apos;t bet below
                    </div>
                  </div>
                )}
              </div>

              {gap.why && (
                <div className="mt-2 text-[11px] font-mono text-muted-foreground/70 leading-relaxed">
                  {gap.why}
                </div>
              )}
            </div>
          );
        })}

        {data?.computed_at && (
          <div className="px-5 py-2 text-[11px] font-mono text-muted-foreground/50 border-t border-white/[0.03]">
            Updated {new Date(data.computed_at).toLocaleTimeString()} · best book vs median devigged consensus, ≥3 pts
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/* ─── Agent Card ─── */
function AgentCard({ title, icon: Icon, agent, color }: {
  title: string;
  icon: React.ElementType;
  agent: SwarmAgent;
  color: "emerald" | "blue" | "purple";
}) {
  const borderClass = { emerald: "cave-border-profit", blue: "cave-border-bone", purple: "cave-border-ochre" }[color];
  const iconColor   = { emerald: "text-emerald-400",    blue: "text-amber-400",   purple: "text-primary"   }[color];

  return (
    <Card className={cn("glass-card hover-elevate overflow-hidden", borderClass)}>
      <CardHeader className="pb-3 border-b border-white/5 bg-white/[0.02]">
        <div className="flex items-center gap-2 mb-3">
          <div className={cn("p-1.5 rounded-md bg-white/5", iconColor)}>
            <Icon className="w-4 h-4" />
          </div>
          <span className="text-[11px] font-black uppercase tracking-[0.2em] text-muted-foreground">{title}</span>
        </div>
        <h3 className="text-lg font-black tracking-tight leading-snug">{agent.primary_single || "Analyzing..."}</h3>
        <div className="flex items-center gap-2 mt-2 flex-wrap">
          {agent.bet_structure && <BetStructureBadge structure={agent.bet_structure} />}
          {agent.primary_odds && (
            <span className="text-base font-black text-primary tabular-nums">{agent.primary_odds}</span>
          )}
          {agent.implied_prob != null && (
            <Badge className="bg-white/5 text-muted-foreground border-white/10 text-[11px] font-black">
              {agent.implied_prob}% MKT
            </Badge>
          )}
        </div>
        {agent.implied_prob != null && (
          <div className="mt-3"><LockMeter impliedProb={agent.implied_prob} modelProb={agent.model_prob} /></div>
        )}
      </CardHeader>
      <CardContent className="pt-4 space-y-3">
        {agent.omni_report && (
          <p className="text-xs text-muted-foreground leading-relaxed font-medium italic border-l-2 border-white/10 pl-3">
            "{agent.omni_report}"
          </p>
        )}
        {agent.sgp_blueprint && agent.sgp_blueprint.length > 0 && (
          <div className="space-y-2 mt-3">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground flex items-center gap-1">
              <GitMerge className="w-3 h-3" /> SGP Blueprint
            </div>
            {agent.sgp_blueprint.map((leg, i) => (
              <div key={i} className="p-3 rounded-lg bg-white/[0.03] border border-white/5 hover:border-primary/20 transition-colors">
                <div className="flex items-center gap-2 mb-1">
                  <span className="text-[11px] font-black text-primary uppercase">{leg.label}</span>
                </div>
                <div className="text-sm font-bold">{leg.value}</div>
                <div className="text-[11px] text-muted-foreground mt-1 italic">{leg.rationale}</div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/* ─── Advanced Tools: Standings / Opponent Defensive Rank / Starting Lineups / Props ─── */
interface TeamRatingRow {
  display: string; games: number; scored_pg: number; allowed_pg: number;
  off_rating: number; def_rating: number;
}
interface TeamRatingsResp { status: string; teams?: Record<string, TeamRatingRow> }

// Club soccer — Poisson attack/defense (fit per league). Different scale/sign
// than TeamRatingRow: higher defense here = stronger D (see /club-ratings docstring).
interface ClubRatingRow {
  display: string; league: string; attack: number; defense: number;
  eigen_rating?: number; n_matches?: number; aliases?: string[];
}
interface ClubRatingsResp { status: string; teams?: Record<string, ClubRatingRow> }

interface StandingsTeam {
  team: string; record: string; home: string; away: string;
  pointsFor: string; pointsAgainst: string; streak: string; rank?: string;
}
interface StandingsResp { status: string; league?: string; teams?: StandingsTeam[] }

interface LineupPlayer { name: string; position?: string; jersey?: string }
interface LineupSide { team: string; formation?: string; starters: LineupPlayer[] }
interface LineupsResp { status: string; kickoff?: string; home?: LineupSide; away?: LineupSide }

interface PlayerPropSide { prob?: number; fair_odds?: number | null }
interface PlayerPropResp {
  data?: {
    status?: string; player?: string; stat?: string; line?: number;
    p_over?: number; p_under?: number; weighted_avg?: number; model_mean?: number;
    games_used?: number; over?: PlayerPropSide; under?: PlayerPropSide; note?: string;
  };
  error?: string;
}

function findTeamRating(teams: Record<string, TeamRatingRow> | undefined, name: string): TeamRatingRow | null {
  if (!teams || !name) return null;
  const key = name.toLowerCase().trim();
  const hit = Object.entries(teams).find(([k, v]) =>
    k === key || v.display?.toLowerCase() === key || k.includes(key) || key.includes(k)
  );
  return hit ? hit[1] : null;
}

function findClubRating(teams: Record<string, ClubRatingRow> | undefined, name: string): ClubRatingRow | null {
  if (!teams || !name) return null;
  const key = name.toLowerCase().trim();
  const hit = Object.values(teams).find((v) => {
    const d = v.display.toLowerCase();
    if (d === key || d.includes(key) || key.includes(d)) return true;
    // The fit stores football-data.co.uk's abbreviated name (e.g. "Ath
    // Madrid") — aliases carries the human-friendly phrases ("atletico
    // madrid") the same table pricing already uses, so a search for
    // "Atletico Madrid" still resolves instead of silently coming up empty.
    return (v.aliases ?? []).some((a) => a === key || a.includes(key) || key.includes(a));
  });
  return hit ?? null;
}

function AdvancedToolsCard({ sport, matchup }: { sport: string; matchup: string }) {
  const [open, setOpen] = useState(false);
  const [propPlayer, setPropPlayer] = useState("");
  const [propStat, setPropStat] = useState("");
  const [propLine, setPropLine] = useState("");

  const teams = matchup.split(/\s+vs\.?\s+/i).map((t) => t.trim()).filter(Boolean);
  const [teamA, teamB] = [teams[0] || "", teams[1] || ""];

  const { data: standings, isFetching: standingsLoading } = useQuery({
    queryKey: ["standings", sport, matchup],
    queryFn: async () => {
      const r = await fetch(`/api/standings?sport=${encodeURIComponent(sport)}&matchup=${encodeURIComponent(matchup)}`);
      return r.json() as Promise<StandingsResp>;
    },
    enabled: open && !!matchup,
  });

  const { data: ratings, isFetching: ratingsLoading } = useQuery({
    queryKey: ["team-ratings", sport],
    queryFn: async () => {
      const r = await fetch(`/api/team-ratings?sport=${encodeURIComponent(sport)}`);
      return r.json() as Promise<TeamRatingsResp>;
    },
    enabled: open,
  });

  const { data: clubRatings, isFetching: clubRatingsLoading } = useQuery({
    queryKey: ["club-ratings", sport],
    queryFn: async () => {
      const r = await fetch(`/api/club-ratings`);
      return r.json() as Promise<ClubRatingsResp>;
    },
    enabled: open && (sport === "SOCCER" || sport === "UCL"),
  });

  const { data: lineups, isFetching: lineupsLoading } = useQuery({
    queryKey: ["starting-lineups", sport, matchup],
    queryFn: async () => {
      const r = await fetch(`/api/starting-lineups?sport=${encodeURIComponent(sport)}&matchup=${encodeURIComponent(matchup)}`);
      return r.json() as Promise<LineupsResp>;
    },
    enabled: open && teams.length === 2,
  });

  const { mutate: lookupProp, data: propData, isPending: propPending, error: propError } = useMutation({
    mutationFn: async () => {
      const r = await fetch("/api/player-prop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sport, player: propPlayer, stat: propStat, line: Number(propLine) }),
      });
      const json = (await r.json()) as PlayerPropResp;
      if (!r.ok) throw new Error(json.error || "Prop lookup failed");
      return json;
    },
  });

  const ratingA = findTeamRating(ratings?.teams, teamA);
  const ratingB = findTeamRating(ratings?.teams, teamB);
  const clubA = ratingA ? null : findClubRating(clubRatings?.teams, teamA);
  const clubB = ratingB ? null : findClubRating(clubRatings?.teams, teamB);
  const prop = propData?.data;

  return (
    <Card className="glass-card overflow-hidden">
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between px-6 py-4 hover:bg-white/[0.02] transition-colors"
      >
        <span className="text-xs font-black uppercase tracking-[0.3em] text-muted-foreground flex items-center gap-2">
          <ListOrdered className="w-4 h-4 text-primary" /> Advanced Tools
        </span>
        <ChevronDown className={cn("w-4 h-4 text-muted-foreground transition-transform", open && "rotate-180")} />
      </button>

      {open && (
        <CardContent className="pt-0 pb-6 space-y-6 border-t border-white/5">
          {/* Standings */}
          <div className="pt-5 space-y-2">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <Trophy className="w-3 h-3 text-primary" /> Standings
              {standingsLoading && <RefreshCw className="w-3 h-3 animate-spin" />}
            </div>
            {standings?.status === "OK" && standings.teams?.length ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {standings.teams.map((t) => (
                  <div key={t.team} className="p-3 rounded-lg bg-white/[0.03] border border-white/5">
                    <div className="text-sm font-bold">{t.team}{t.rank ? ` (#${t.rank})` : ""}</div>
                    <div className="text-[11px] text-muted-foreground font-mono mt-0.5">
                      {t.record && `Record ${t.record}`}
                      {t.pointsFor && ` · GF ${t.pointsFor}`}
                      {t.pointsAgainst && ` · GA ${t.pointsAgainst}`}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-muted-foreground italic">
                {standingsLoading ? "loading real ESPN standings..." : "no standings match for this matchup"}
              </p>
            )}
          </div>

          {/* Opponent Defensive Rank */}
          <div className="space-y-2">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <ShieldAlert className="w-3 h-3 text-primary" /> Opponent Defensive Rank
              {(ratingsLoading || clubRatingsLoading) && <RefreshCw className="w-3 h-3 animate-spin" />}
            </div>
            {ratingA || ratingB || clubA || clubB ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {[[teamA, ratingA, clubA], [teamB, ratingB, clubB]].map(([name, r, c], i) => {
                  const row = r as TeamRatingRow | null;
                  const club = c as ClubRatingRow | null;
                  const label = name as string;
                  if (row) {
                    return (
                      <div key={i} className="p-3 rounded-lg bg-white/[0.03] border border-white/5">
                        <div className="text-sm font-bold">{row.display}</div>
                        <div className="text-[11px] text-muted-foreground font-mono mt-0.5">
                          OFF {row.off_rating.toFixed(2)} · DEF {row.def_rating.toFixed(2)} (lower = stronger D) ·
                          {" "}allowed {row.allowed_pg.toFixed(2)}/gm ({row.games}g)
                        </div>
                      </div>
                    );
                  }
                  if (club) {
                    return (
                      <div key={i} className="p-3 rounded-lg bg-white/[0.03] border border-white/5">
                        <div className="text-sm font-bold">{club.display} <span className="text-muted-foreground font-normal">· {club.league}</span></div>
                        <div className="text-[11px] text-muted-foreground font-mono mt-0.5">
                          ATK {club.attack.toFixed(2)} · DEF {club.defense.toFixed(2)} (higher = stronger D) ·
                          {" "}{club.n_matches}g fit
                        </div>
                      </div>
                    );
                  }
                  return label ? (
                    <div key={i} className="p-3 rounded-lg bg-white/[0.03] border border-white/5">
                      <div className="text-sm font-bold text-muted-foreground">{label}</div>
                      <div className="text-[11px] text-muted-foreground/60 italic mt-0.5">no fitted rating for this team</div>
                    </div>
                  ) : null;
                })}
              </div>
            ) : (
              <p className="text-[11px] text-muted-foreground italic">
                {ratingsLoading || clubRatingsLoading ? "loading fitted off/def ratings..." : "no ratings available for this sport/matchup"}
              </p>
            )}
          </div>

          {/* Starting Lineups */}
          <div className="space-y-2">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <Users className="w-3 h-3 text-primary" /> Starting Lineups
              {lineupsLoading && <RefreshCw className="w-3 h-3 animate-spin" />}
            </div>
            {lineups?.status === "OK" && lineups.home && lineups.away ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {[lineups.home, lineups.away].map((side) => (
                  <div key={side.team} className="p-3 rounded-lg bg-white/[0.03] border border-white/5">
                    <div className="text-sm font-bold flex items-center justify-between">
                      {side.team}
                      {side.formation && <span className="text-[11px] font-mono text-primary">{side.formation}</span>}
                    </div>
                    <div className="text-[11px] text-muted-foreground mt-1 leading-relaxed">
                      {side.starters.map((p) => p.name).join(", ")}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-muted-foreground italic">
                {lineupsLoading
                  ? "checking ESPN for confirmed lineups..."
                  : lineups?.status === "NOT_RELEASED"
                  ? `not released yet — ESPN posts lineups ~45-60min before kickoff${lineups.kickoff ? ` (${new Date(lineups.kickoff).toLocaleString()})` : ""}`
                  : "no lineup feed found for this matchup"}
              </p>
            )}
          </div>

          {/* Props */}
          <div className="space-y-2">
            <div className="text-[11px] font-black uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <DollarSign className="w-3 h-3 text-primary" /> Props
            </div>
            <div className="flex flex-col sm:flex-row gap-2">
              <Input
                placeholder="Player name"
                value={propPlayer}
                onChange={(e) => setPropPlayer(e.target.value)}
                className="h-9 bg-white/5 border-white/10 text-xs"
              />
              <Input
                placeholder="Stat (e.g. points)"
                value={propStat}
                onChange={(e) => setPropStat(e.target.value)}
                className="h-9 bg-white/5 border-white/10 text-xs sm:w-40"
              />
              <Input
                placeholder="Line"
                value={propLine}
                onChange={(e) => setPropLine(e.target.value)}
                className="h-9 bg-white/5 border-white/10 text-xs sm:w-24"
              />
              <Button
                onClick={() => lookupProp()}
                disabled={propPending || !propPlayer || !propStat || !propLine}
                className="h-9 px-4 text-[11px] font-black tracking-widest shrink-0"
              >
                {propPending ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : "PRICE IT"}
              </Button>
            </div>
            {propError && <p className="text-[11px] text-red-400">{(propError as Error).message}</p>}
            {prop && (
              <div className="p-3 rounded-lg bg-white/[0.03] border border-white/5 text-xs space-y-1">
                <div className="font-bold">{prop.player} — {prop.stat} {prop.line}</div>
                {prop.status === "OK" || prop.status === "SMALL_SAMPLE" ? (
                  <div className="font-mono text-muted-foreground">
                    Over {((prop.p_over ?? 0) * 100).toFixed(1)}%
                    {prop.over?.fair_odds != null && ` (fair ${prop.over.fair_odds})`}
                    {" · "}Under {((prop.p_under ?? 0) * 100).toFixed(1)}%
                    {prop.under?.fair_odds != null && ` (fair ${prop.under.fair_odds})`}
                    {" · "}avg {prop.weighted_avg} over {prop.games_used}g
                  </div>
                ) : (
                  <div className="text-muted-foreground italic">{prop.note || "no data — not estimating"}</div>
                )}
              </div>
            )}
          </div>
        </CardContent>
      )}
    </Card>
  );
}

/* ─── Main Page ─── */
export default function GameBreakdown() {
  const [matchup, setMatchup] = useState("");
  // Default to a sport that is actually running. NBA was hardcoded here, so
  // the app opened every session on an offseason league — an empty board
  // that reads like the scanner is broken. Soccer is live (club season
  // opened 2026-08-08) alongside NFL preseason and tennis.
  const [sport, setSport]     = useState("SOCCER");

  const { mutate: analyze, data: swarmData, isPending: swarmPending, error: swarmError } = useMutation({
    mutationFn: async () => {
      const res = await fetch("/api/analyze-unified", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ matchup, sport }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ message: "Server error" }));
        throw new Error(err.message || err.error || "Analysis failed");
      }
      return res.json() as Promise<AnalyzeResult>;
    },
  });

  const { mutate: getProphet, data: prophetData, isPending: prophetPending } = useMutation({
    mutationFn: async () => {
      const res = await fetch(`/api/prophet?sport=${sport}`);
      if (!res.ok) throw new Error("Prophet failed");
      return res.json() as Promise<ProphetResult>;
    },
  });

  const isLoading  = swarmPending || prophetPending;
  const quant      = swarmData?.swarm_report?.quant      || swarmData?.quant;
  const simulation = swarmData?.swarm_report?.simulation || swarmData?.simulation;

  return (
    <div className="min-h-screen bg-background bg-grid">
      <div className="max-w-7xl mx-auto space-y-10">

        {/* ── Header ── */}
        <header className="flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Badge className="bg-primary/10 text-primary border-primary/20 font-black tracking-widest text-[11px]">
                V17.0 SYSTEM_PURIFIED
              </Badge>
              <div className="h-1 w-1 rounded-full bg-emerald-500 animate-pulse" />
              <span className="text-[11px] font-mono text-emerald-500 uppercase font-bold">Engine Live</span>
            </div>
            <h1 className="text-5xl md:text-7xl font-black tracking-tighter uppercase italic">
              CTE <span className="text-primary">LOCKS</span>
            </h1>
            <p className="text-muted-foreground text-sm font-medium tracking-tight max-w-md">
              Institutional-grade market extraction. High-conviction predictive modeling.
              <span className="text-primary ml-1">Brutally honest.</span>
            </p>
          </div>

          <div className="flex flex-nowrap items-center gap-2 bg-white/5 p-1.5 rounded-2xl border border-white/10 backdrop-blur-sm overflow-x-auto scrollbar-none">
            {SPORTS.map((s) => (
              <button
                key={s}
                onClick={() => setSport(s)}
                className={cn(
                  "px-3 py-1.5 rounded-xl text-[11px] font-black transition-all tracking-widest uppercase",
                  sport === s
                    ? "bg-primary text-primary-foreground shadow-lg shadow-primary/20"
                    : "hover:bg-white/5 text-muted-foreground"
                )}
              >
                {s}
              </button>
            ))}
          </div>
        </header>

        {/* ── Sharp Panel — always visible, auto-loads ── */}
        <SharpPanel sport={sport} />

        {/* ── Day Card — bank-builder ticket + Kelly singles, Stake floors ── */}
        <DayCard sport={sport} />

        {/* ── Live Scan — in-play fair pricing, club soccer + UEFA cups ── */}
        {(sport === "SOCCER" || sport === "UCL") && <LiveScan />}

        {/* ── CFB week board — ranks, records, DK line (sharp-anchor engine) ── */}
        {sport === "CFB" && <CfbBoard />}

        {/* ── Search ── */}
        <div className="glass p-5 rounded-2xl shadow-2xl relative overflow-hidden group">
          <div className="absolute inset-0 bg-gradient-to-r from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity" />
          <div className="relative z-10 flex flex-col md:flex-row gap-3">
            <div className="relative flex-1">
              <Swords className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-muted-foreground" />
              <Input
                placeholder="ENTER MATCHUP (e.g. Lakers vs Celtics)"
                value={matchup}
                onChange={(e) => setMatchup(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && matchup && analyze()}
                className="pl-12 h-12 bg-white/5 border-white/10 text-base font-bold placeholder:text-muted-foreground/30 rounded-xl focus-visible:ring-primary/50"
              />
            </div>
            <Button
              onClick={() => analyze()}
              disabled={isLoading || !matchup}
              className="h-12 px-6 rounded-xl bg-primary text-primary-foreground font-black tracking-widest hover:scale-[1.02] active:scale-[0.98] transition-all disabled:opacity-50"
            >
              {swarmPending ? <RefreshCw className="w-5 h-5 animate-spin" /> : <>ANALYZE <Zap className="ml-2 w-4 h-4 fill-current" /></>}
            </Button>
            <Button
              onClick={() => getProphet()}
              disabled={isLoading}
              variant="outline"
              className="h-12 px-6 rounded-xl border-primary/30 text-primary font-black tracking-widest hover:bg-primary/10 transition-all"
            >
              {prophetPending ? <RefreshCw className="w-5 h-5 animate-spin" /> : <>PROPHET <Star className="ml-2 w-4 h-4" /></>}
            </Button>
          </div>
        </div>

        {/* ── Error ── */}
        {swarmError && (
          <div className="border border-red-500/30 bg-red-500/5 p-4 rounded-xl flex items-center gap-3">
            <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
            <p className="text-sm text-red-300 font-medium">{(swarmError as Error).message}</p>
          </div>
        )}

        {/* ── Loading ── */}
        {isLoading && (
          <div className="py-16 flex flex-col items-center justify-center space-y-5 animate-in fade-in zoom-in duration-500">
            <div className="relative w-20 h-20">
              <div className="absolute inset-0 rounded-full border-4 border-primary/20" />
              <div className="absolute inset-0 rounded-full border-4 border-t-primary animate-spin" />
              <Binary className="absolute inset-0 m-auto w-7 h-7 text-primary animate-pulse" />
            </div>
            <div className="text-center space-y-1">
              <p className="text-lg font-black tracking-widest uppercase italic animate-pulse">Scanning Market Sigmas...</p>
              <p className="text-xs font-mono text-muted-foreground">Ingesting live odds from Pinnacle & DraftKings</p>
            </div>
          </div>
        )}

        {(swarmData || prophetData) && <AiNotice text={(swarmData as { ai_notice?: string } | undefined)?.ai_notice ?? prophetData?.ai_notice} />}

        {/* ── Prophet Result ── */}
        {prophetData && !swarmData && (
          <div className="animate-in slide-in-from-bottom-8 duration-700">
            <Card className="glass-card cave-border-profit overflow-hidden">
              <CardHeader className="bg-emerald-500/5 border-b border-emerald-500/20 px-6 py-4">
                <div className="flex items-center justify-between">
                  <CardTitle className="text-xs font-black uppercase tracking-[0.3em] text-emerald-400 flex items-center gap-2">
                    <Trophy className="w-4 h-4" /> Prophet — Pick of the Day
                  </CardTitle>
                  <div className="flex items-center gap-2">
                    {prophetData.implied_prob != null && (
                      <Badge className="bg-white/5 text-muted-foreground border-white/10 text-[11px] font-black">
                        {prophetData.implied_prob}% MKT
                      </Badge>
                    )}
                    <Badge variant="outline" className="text-[11px] font-mono text-muted-foreground">
                      {prophetData.recommended_unit}
                    </Badge>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="p-6 space-y-5">
                {/* Selection + game */}
                <div className="space-y-2">
                  <h3 className="text-2xl font-black tracking-tight">{prophetData.selection}</h3>
                  <div className="flex items-center gap-2 flex-wrap">
                    <BetStructureBadge structure={prophetData.bet_structure} />
                    <p className="text-sm text-muted-foreground font-medium">{prophetData.game_name}</p>
                  </div>
                </div>

                {/* Quality rule: winning > value. Fires when market favors the other side ≥55% */}
                {prophetData.upset_alert && (
                  <div className="flex items-start gap-2.5 px-4 py-3 rounded-lg border"
                    style={{ background: "rgba(248,113,113,0.08)", borderColor: "rgba(248,113,113,0.35)" }}>
                    <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" style={{ color: "#f87171" }} />
                    <p className="text-xs font-bold leading-relaxed" style={{ color: "#f87171" }}>
                      {prophetData.upset_alert}
                    </p>
                  </div>
                )}

                {/* Odds row */}
                <div className="flex items-center gap-6">
                  <div className="text-center">
                    <div className="text-4xl font-black text-primary tabular-nums">{prophetData.odds}</div>
                    <div className="text-[11px] font-mono text-muted-foreground uppercase mt-0.5">Odds</div>
                  </div>
                  {prophetData.devigged_prob != null && (
                    <div className="text-center">
                      <div className="text-2xl font-black tabular-nums" style={{ color: "#C8860A" }}>
                        {prophetData.devigged_prob.toFixed(1)}%
                      </div>
                      <div className="text-[11px] font-mono text-muted-foreground uppercase mt-0.5">True Prob</div>
                    </div>
                  )}
                </div>

                {/* Lock Meter — math-computed only */}
                <LockMeter
                  impliedProb={prophetData.implied_prob}
                  edgePct={prophetData.edge_pct}
                />

                {/* Payout Calculator */}
                <WagerCalculator
                  odds={prophetData.odds}
                  payout100={prophetData.payout_100}
                />

                {/* Logic bullets */}
                {prophetData.logic_bullets?.length > 0 && (
                  <div className="space-y-2 pt-1">
                    <div className="text-[11px] font-black uppercase tracking-[0.25em] text-muted-foreground flex items-center gap-1">
                      <TrendingUp className="w-3 h-3" /> Edge Rationale
                    </div>
                    {prophetData.logic_bullets.map((b, i) => (
                      <div key={i} className="flex items-start gap-2 text-xs text-muted-foreground">
                        <ChevronRight className="w-3 h-3 shrink-0 mt-0.5 text-primary" />
                        <span>{b}</span>
                      </div>
                    ))}
                  </div>
                )}

                {/* Correlated insight */}
                {prophetData.correlated_insight && (
                  <div className="p-3 rounded-lg bg-primary/5 border border-primary/10 text-xs text-primary italic">
                    <GitMerge className="w-3 h-3 inline mr-1" />
                    {prophetData.correlated_insight}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        )}

        {/* ── Swarm Results ── */}
        {swarmData && (
          <div className="space-y-8 animate-in slide-in-from-bottom-8 duration-700">

            {/* Final Verdict */}
            <Card className="glass-card cave-border-ochre overflow-hidden animate-scan">
              <CardHeader className="bg-primary/5 border-b border-primary/20 px-6 py-4">
                <div className="flex items-center justify-between">
                  <CardTitle className="text-xs font-black uppercase tracking-[0.3em] text-primary flex items-center gap-2">
                    <ShieldAlert className="w-4 h-4" /> Final Verdict
                  </CardTitle>
                  {swarmData.implied_prob != null && (
                    <Badge className="bg-white/5 text-muted-foreground border-white/10 text-[11px] font-black">
                      {swarmData.implied_prob}% MKT
                    </Badge>
                  )}
                </div>
              </CardHeader>
              <CardContent className="p-6 space-y-4">
                <div className="space-y-2">
                  <h3 className="text-2xl font-black tracking-tight">{swarmData.primary_single || "Analysis Complete"}</h3>
                  <div className="flex items-center gap-2 flex-wrap">
                    <BetStructureBadge structure={swarmData.bet_structure} />
                    {swarmData.primary_odds && (
                      <span className="text-xl font-black text-primary tabular-nums">{swarmData.primary_odds}</span>
                    )}
                    {swarmData.pick_grade && <GradeBadge g={swarmData.pick_grade} />}
                  </div>
                </div>
                {swarmData.pick_grade?.grade === "LEAN" && (
                  <div className="p-3 rounded-lg border text-xs font-bold"
                       style={{ borderColor: "#b4530966", background: "#b4530915", color: "#e8955f" }}>
                    LEAN — model gives {(swarmData.pick_grade.win_prob * 100).toFixed(0)}%
                    {" "}({swarmData.pick_grade.side} [{swarmData.pick_grade.market}]).
                    NOT a lock: loses ~{(100 - swarmData.pick_grade.win_prob * 100).toFixed(0)} of 100.
                    Small single only — never a parlay anchor. Profit here comes from volume, not one bet.
                  </div>
                )}
                {swarmData.implied_prob != null && (
                  <LockMeter impliedProb={swarmData.implied_prob} modelProb={swarmData.model_prob} />
                )}
                {swarmData.omni_report && (
                  <p className="text-sm text-muted-foreground leading-relaxed font-medium italic border-l-2 border-primary/30 pl-4">
                    "{swarmData.omni_report}"
                  </p>
                )}
                {swarmData.sgp_blueprint && swarmData.sgp_blueprint.length > 0 && (
                  <div className="grid gap-2 mt-4">
                    <div className="text-[11px] font-black uppercase tracking-widest text-primary flex items-center gap-1">
                      <GitMerge className="w-3 h-3" /> Recommended SGP
                    </div>
                    {swarmData.sgp_blueprint.map((leg, i) => (
                      <div key={i} className="p-3 rounded-lg bg-primary/5 border border-primary/10 hover:border-primary/30 transition-colors">
                        <div className="text-[11px] font-black text-primary uppercase mb-0.5">{leg.label}</div>
                        <div className="text-sm font-bold">{leg.value}</div>
                        <div className="text-[11px] text-muted-foreground mt-0.5 italic">{leg.rationale}</div>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Advanced Tools — Standings, Opponent Def Rank, Starting Lineups, Props */}
            <AdvancedToolsCard sport={sport} matchup={matchup} />

            {/* Poisson distribution — real model output (soccer) */}
            {swarmData.simulated_ladder && (
              <WinLadderCard
                rows={swarmData.simulated_ladder}
                best={swarmData.most_likely_pick}
                skill={swarmData.model_skill}
                gate={swarmData.model_gate}
              />
            )}
            {swarmData.club_profile && <ClubFormCard p={swarmData.club_profile} />}
            {swarmData.poisson && <PoissonChart poisson={swarmData.poisson} />}
            {swarmData.market_context && (
              <MarketContextCard ctx={swarmData.market_context} />
            )}

            {/* Agent Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {quant      && <AgentCard title="Quant Agent — Pure EV"          icon={BarChart3} agent={quant}      color="emerald" />}
              {simulation && <AgentCard title="Simulation Agent — Situational" icon={Activity}  agent={simulation} color="blue"    />}
            </div>

            {/* Audit Verdict */}
            {swarmData.swarm_report?.audit_verdict && (
              <div className="p-4 rounded-xl bg-white/[0.02] border border-white/5 text-xs text-muted-foreground italic flex items-start gap-3">
                <Target className="w-4 h-4 shrink-0 text-primary mt-0.5" />
                <div>
                  <span className="text-[11px] font-black text-primary uppercase tracking-widest block mb-1">Audit Verdict</span>
                  {swarmData.swarm_report.audit_verdict}
                </div>
              </div>
            )}

            {/* Footer Hash */}
            <div className="flex justify-center pt-8 pb-4 opacity-20 hover:opacity-100 transition-opacity">
              <div className="flex items-center gap-4 text-[11px] font-mono tracking-widest uppercase">
                <span>System: CTE_LOCKS_V17</span>
                <span className="w-1 h-1 rounded-full bg-muted-foreground" />
                <span>Hash: {swarmData.hash}</span>
                <span className="w-1 h-1 rounded-full bg-muted-foreground" />
                <span>Status: SYSTEM_PURIFIED</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
