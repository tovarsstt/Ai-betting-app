// Shown above anything an LLM chose. The server sends the text (src/utils/aiPicks.ts) so every screen says the same thing.
export function AiNotice({ text }: { text?: string }) {
  if (!text) return null;
  return (
    <p role="note" className="border border-amber-500/40 bg-amber-500/10 text-amber-200 text-xs font-medium px-4 py-3">
      {text}
    </p>
  );
}
