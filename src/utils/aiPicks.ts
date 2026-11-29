// An LLM can write an opinion; it cannot measure a probability. Every number it volunteers about how good a pick is gets removed
// before the server adds its own (market-derived) math, and the response is stamped as not validated.

export const AI_NUMBER_KEYS: ReadonlySet<string> = new Set([
  'win_prob', 'ev', 'ev_pct', 'expected_value', 'edge', 'edge_pct', 'units', 'kelly', 'kelly_stake', 'kelly_units', 'kelly_sizing_usd',
  'confidence', 'confidence_score', 'lock_score', 'probability', 'true_prob', 'model_prob',
]);

export function stripAiNumbers<T>(value: T): T {
  if (Array.isArray(value)) return value.map(v => stripAiNumbers(v)) as unknown as T;
  if (value === null || typeof value !== 'object') return value;
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter(([key]) => !AI_NUMBER_KEYS.has(key.toLowerCase()))
      .map(([key, v]) => [key, stripAiNumbers(v)]),
  ) as T;
}

export const AI_PICK_NOTICE =
  'Selección escrita por IA, sin modelo validado: es una opinión, no una predicción probada. El único porcentaje que cuenta es el del mercado.';

export const AI_STAMP = { model_validated: false, ai_notice: AI_PICK_NOTICE } as const;
