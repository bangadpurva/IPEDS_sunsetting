// Health check for uptime monitors. Reports only whether things are configured, never values.
import { modelEnabled } from '../coach/providers.ts';

export function GET() {
  const env = process.env as Record<string, string | undefined>;
  return Response.json(
    { ok: true, service: 'viascope', coach: modelEnabled(env) ? 'ai_assisted' : 'rules_only', time: new Date().toISOString() },
    { headers: { 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' } },
  );
}
