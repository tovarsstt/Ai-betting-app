import { useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Layers, Target, ShieldCheck, RefreshCw } from "lucide-react";
import { useMutation } from "@tanstack/react-query";
import { cn } from "@/lib/utils";

/* ─── Types mirror scripts/bank_builder.py output — real model numbers only ─── */
interface KillPath {
  event: string;
  prob: number;
}

interface DayCardLeg {
  match: string;
  selection: string;
  decimal: number;
  prob: number;
  min_odds: number;
  kill?: KillPath | null;
}

interface DayCardTicket {
  legs: DayCardLeg[];
  combined: number;
  joint_prob: number;
  min_combined: number;
  ev_pct: number;
  lane: string;
}

interface DayCardSingle {
  match: string;
  selection: string;
  decimal: number;
  prob: number;
  ev_pct: number;
  stake_pct: number;
  min_odds: number;
  stake_usd?: number;
  kill?: KillPath | null;
}

interface MatchVerdict {
  match: string;
  selection: string;
  decimal: number;
  prob: number;
  ev_pct: number;
  verdict: "BET" | "LEAN" | "NO_BET";
  min_odds: number;
  kill?: KillPath | null;
  // Rule 30 — set only when this sport's model was measured losing to the
  // market (model_gate.py). min_odds above is still the model's own floor;
  // it must NOT be read as "bet it above this price" the way a normal
  // NO_BET's floor can, because the probability behind it is unvalidated.
  model_gate?: string | null;
}

interface DayCardData {
  tickets: DayCardTicket[];
  singles: DayCardSingle[];
  per_match?: MatchVerdict[];
  pass: boolean;
  note: string;
}

const BANKROLL_KEY = "caveman_bankroll";
// F1 excluded: outright race markets don't fit the ML/day-card shape.
const SUPPORTED = ["SOCCER", "UCL", "NBA", "WNBA", "NFL", "CFB", "MLB", "NHL", "TENNIS"];

// Ledger stores American odds; the card works in decimal.
function decToAmerican(dec: number): number {
  return dec >= 2 ? Math.round((dec - 1) * 100) : Math.round(-100 / (dec - 1));
}

// The numbers come from a Python engine: a missing/NaN field must render "—", not throw
// (a TypeError inside render blanks the whole page) and never print "NaN%".
const fx = (n: unknown, d = 2): string => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "—");
const pc = (n: unknown, d = 0): string => (typeof n === "number" && Number.isFinite(n) ? (n * 100).toFixed(d) : "—");
const sgn = (n: unknown): string => (typeof n === "number" && n > 0 ? "+" : "");

/* The model-priced top way this pick loses — shown so no leg is bet blind. */
function KillLine({ kill }: { kill?: KillPath | null }) {
  if (!kill) return null;
  return (
    <span className="font-mono text-[11px] text-muted-foreground whitespace-nowrap">
      dies on: {kill.event} ({pc(kill.prob)}%)
    </span>
  );
}

/* Rule 30 — this sport's model was measured losing to the market. The floor
   number is still the model's own math, so it must NOT read as "bet it
   above this price" the way a normal NO_BET's floor does. */
function GateNote() {
  return (
    <span className="font-mono text-[11px] font-black uppercase tracking-widest text-muted-foreground whitespace-nowrap">
      no bet — rule 30
    </span>
  );
}

/* Bet on Stake only when its on-screen price clears this floor. */
function StakeFloor({ floor }: { floor?: number }) {
  return (
    <span className="font-mono text-xs font-black text-primary whitespace-nowrap">
      STAKE ≥ {fx(floor)}
    </span>
  );
}

export function DayCard({ sport }: { sport: string }) {
  const [bankroll, setBankroll] = useState(() => {
    try { return localStorage.getItem(BANKROLL_KEY) ?? "200"; } catch { return "200"; }
  });
  // keyed by CONTENT (game + selection), not list position: after a new BUILD index 0 is a different pick
  const [logged, setLogged] = useState<Set<string>>(new Set());
  const pickKey = (game: string, selection: string) => `${game}|${selection}`;

  // Book a pick into the ledger — predicted_prob is what feeds calibration,
  // closing-odds capture grades it vs the close. The learning loop.
  const { mutate: logPick, isPending: logPending } = useMutation({
    mutationFn: async (p: { key: string; game: string; selection: string; decimal: number; prob?: number; stakeUnits?: number }) => {
      const res = await fetch("/api/ledger/pick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          // the sport the card was BUILT for, not whatever tab is selected now
          sport: built?.sport ?? sport, game: p.game, selection: p.selection,
          odds: decToAmerican(p.decimal),
          stake_units: p.stakeUnits && p.stakeUnits > 0 ? p.stakeUnits : 1,
          predicted_prob: p.prob,
          source: "day_card",
        }),
      });
      if (!res.ok) throw new Error("Ledger write failed");   // a 200 with duplicate:true also means "already booked"
      return p.key;
    },
    onSuccess: (key) => setLogged((prev) => new Set(prev).add(key)),
  });

  function LogButton({ p }: { p: { key: string; game: string; selection: string; decimal: number; prob?: number; stakeUnits?: number } }) {
    const done = logged.has(p.key);
    return (
      <Button
        size="sm" variant={done ? "outline" : "default"}
        disabled={done || logPending}
        aria-label={done ? `Logged: ${p.selection}` : `Log pick to ledger: ${p.selection}`}
        onClick={() => logPick(p)}
        className="h-6 px-2 text-[11px] font-black tracking-widest uppercase shrink-0"
      >
        {done ? "LOGGED" : "LOG"}
      </Button>
    );
  }

  const { mutate: build, data: built, isPending, error } = useMutation({
    mutationFn: async () => {
      const builtFor = sport;
      const bank = Number(bankroll) > 0 ? Number(bankroll) : undefined;
      if (bank) { try { localStorage.setItem(BANKROLL_KEY, String(bank)); } catch { /* private mode: not fatal */ } }
      const res = await fetch("/api/bank-builder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ live: true, sport: builtFor, bankroll: bank }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null) as { message?: string } | null;
        throw new Error(body?.message || `Day card failed (${res.status})`);
      }
      const json = await res.json() as { data: DayCardData };
      return { sport: builtFor, data: json.data };
    },
  });
  // A card built for another sport tab must not stay on screen (its LOG would book it under this tab's sport).
  const data = built && built.sport === sport ? built.data : undefined;
  const tickets = data?.tickets ?? [];
  const singles = data?.singles ?? [];

  if (!SUPPORTED.includes(sport)) return null;
  const isSoccer = sport === "SOCCER";

  return (
    <Card className="border-primary/20 bg-card/60">
      <CardHeader className="flex flex-row items-center justify-between gap-4 space-y-0">
        <CardTitle className="flex items-center gap-2 text-sm font-black uppercase tracking-widest">
          <Layers className="h-4 w-4 text-primary" />
          Day Card — Bank Builder
          <Badge className="bg-primary/10 text-primary border-primary/20 text-[11px] font-black">
            3–5X LANE + KELLY SINGLES
          </Badge>
        </CardTitle>
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-mono text-muted-foreground uppercase">Bank $</span>
          <Input
            value={bankroll}
            aria-label="Bankroll in dollars"
            onChange={(e) => setBankroll(e.target.value.replace(/[^0-9.]/g, ""))}
            className="h-8 w-20 font-mono text-xs"
            inputMode="decimal"
          />
          <Button
            size="sm"
            onClick={() => build()}
            disabled={isPending}
            className="h-8 font-black tracking-widest text-[11px] uppercase"
          >
            {isPending ? <RefreshCw className="h-3 w-3 animate-spin" /> : "Build"}
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-5">
        {error != null && (
          <p className="text-xs font-mono text-red-400">
            {error instanceof Error ? error.message : "Failed — is the live odds key set?"}
          </p>
        )}

        {!data && !isPending && error == null && (
          <p className="text-xs text-muted-foreground">
            {isSoccer
              ? "One click: live slate → devig → Poisson → the day's ticket and Kelly-sized singles, each with its Stake price floor."
              : `One click: live ${sport} slate → Pinnacle fair line → best price across books → ticket and Kelly-sized singles with Stake floors.`}
            {" "}Uses one Odds API request, cached 10 min.
          </p>
        )}

        {data?.pass && tickets.length === 0 && singles.length === 0 && (
          <div className="rounded-xl border border-white/10 bg-white/5 p-4">
            <p className="text-sm font-black uppercase tracking-wide">No ticket, no sized single today.</p>
            <p className="text-xs text-muted-foreground mt-1">
              {data.per_match && data.per_match.length > 0 && data.per_match.every((m) => m.model_gate)
                ? `${sport}'s model was measured losing to the market (rule 30) — this board issues no standalone picks today, price or not.`
                : "Best option per match below — BET rows are playable, NO BET rows show the Stake price that would make them playable."}
            </p>
          </div>
        )}

        {/* ── Tickets: the 3-5x growth lane ── */}
        {tickets.map((t, i) => (
          <div key={i} className="rounded-xl border border-primary/25 bg-primary/5 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-sm font-black uppercase">
                <Target className="h-4 w-4 text-primary" />
                Ticket x{fx(t.combined)}
                {t.lane && t.lane !== "target" && (
                  <Badge variant="outline" className="text-[11px]">OFF-LANE {t.lane.toUpperCase()}</Badge>
                )}
              </span>
              <span className="font-mono text-xs">
                win {pc(t.joint_prob)}% · EV {sgn(t.ev_pct)}{fx(t.ev_pct, 1)}%
              </span>
            </div>
            {(t.legs ?? []).map((l, j) => (
              <div key={j} className="flex items-center justify-between gap-2 text-sm">
                <span className="font-bold truncate">{l.selection}
                  <span className="text-muted-foreground font-normal text-xs ml-2">{l.match}</span>
                </span>
                <span className="flex items-center gap-3 shrink-0">
                  <KillLine kill={l.kill} />
                  <span className="font-mono text-xs">{fx(l.decimal)}</span>
                  <StakeFloor floor={l.min_odds} />
                </span>
              </div>
            ))}
            <div className="flex items-center justify-between pt-1 border-t border-white/10">
              <p className="text-[11px] font-mono text-muted-foreground">
                playable while combined ≥ {fx(t.min_combined)} on Stake
              </p>
              <LogButton p={{
                key: pickKey((t.legs ?? []).map((l) => l.match).join(" / "), (t.legs ?? []).map((l) => l.selection).join(" + ")),
                game: (t.legs ?? []).map((l) => l.match).join(" / "),
                selection: (t.legs ?? []).map((l) => l.selection).join(" + "),
                decimal: t.combined,
                prob: t.joint_prob,
              }} />
            </div>
          </div>
        ))}

        {/* ── Every match answered: best option + honest verdict ── */}
        {data?.per_match && data.per_match.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[11px] font-black uppercase tracking-widest text-muted-foreground">
              Every match — best option on its board
            </p>
            {data.per_match.map((m, i) => {
              const gated = !!m.model_gate;
              return (
                <div key={i} className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-white/[0.03] px-3 py-2 text-sm">
                  <span className="flex items-center gap-2 min-w-0">
                    <Badge className={cn(
                      "text-[11px] font-black shrink-0 border",
                      m.verdict === "BET" && "bg-primary/15 text-primary border-primary/30",
                      m.verdict === "LEAN" && "bg-white/5 text-foreground border-white/15",
                      m.verdict === "NO_BET" && "bg-transparent text-muted-foreground border-white/10",
                    )}>
                      {m.verdict === "NO_BET" ? "NO BET" : m.verdict}
                    </Badge>
                    <span className={cn("font-bold truncate", m.verdict === "NO_BET" && "text-muted-foreground font-medium")}>
                      {m.selection}
                      <span className="text-muted-foreground font-normal text-xs ml-2">{m.match}</span>
                    </span>
                  </span>
                  <span className="flex items-center gap-3 shrink-0 font-mono text-xs text-muted-foreground">
                    <KillLine kill={m.kill} />
                    <span>win {pc(m.prob)}%</span>
                    <span>EV {sgn(m.ev_pct)}{fx(m.ev_pct, 1)}%</span>
                    {gated ? <GateNote /> : <StakeFloor floor={m.min_odds} />}
                  </span>
                </div>
              );
            })}
            {data.per_match.some((m) => m.model_gate) && (
              <p className="text-[11px] text-muted-foreground pt-1">
                <b className="text-foreground/80">RULE 30</b> — {data.per_match.find((m) => m.model_gate)?.model_gate}.
                Rows marked "no bet — rule 30" are not the floor's fault; the model itself is unvalidated.
              </p>
            )}
            {data.per_match.some((m) => !m.model_gate) && (
              <p className="text-[11px] text-muted-foreground pt-1">
                NO BET = every option on that board loses money at feed prices — play it
                only if Stake shows ≥ the floor. Forcing NO BET rows is how banks die.
              </p>
            )}
          </div>
        )}

        {/* ── Strong singles: bet more, sized by quarter-Kelly ── */}
        {singles.map((s, i) => (
          <div key={i} className="rounded-xl border border-white/10 bg-white/5 p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 text-sm font-black uppercase truncate">
                <ShieldCheck className="h-4 w-4 text-primary shrink-0" />
                {s.selection}
                <span className="text-muted-foreground font-normal text-xs normal-case truncate">{s.match}</span>
              </span>
              <span className="flex items-center gap-2 shrink-0">
                {s.stake_usd != null && (
                  <span className="font-mono text-lg font-black text-primary">${fx(s.stake_usd, 0)}</span>
                )}
                <LogButton p={{
                  key: pickKey(s.match, s.selection),
                  game: s.match,
                  selection: s.selection,
                  decimal: s.decimal,
                  prob: s.prob,
                  stakeUnits: s.stake_pct,
                }} />
              </span>
            </div>
            <div className={cn("flex items-center gap-4 mt-2 font-mono text-xs text-muted-foreground")}>
              <span>win {pc(s.prob)}%</span>
              <span>EV {sgn(s.ev_pct)}{fx(s.ev_pct, 1)}%</span>
              <span>{fx(s.stake_pct, 1)}% of bank</span>
              <StakeFloor floor={s.min_odds} />
              <KillLine kill={s.kill} />
            </div>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
