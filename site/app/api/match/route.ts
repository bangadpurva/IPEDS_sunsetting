import catalogData from './fields.json' with { type: 'json' };
import { askConfiguredModel, modelBudgetPerMinute, modelEnabled } from '../coach/providers.ts';
import { checkCoachRateLimit, takeModelBudget } from '../coach/rate-limit.ts';
import { API_HEADERS, RequestError, clientKey, isAllowedOrigin, readJsonBody } from '../coach/security.ts';
import { cachedMatches, matchPrompt, normalizeGoal, parseMatches, rememberMatches, type CatalogField } from './match.ts';

const catalog = catalogData as CatalogField[];
const json = (body: unknown, status = 200) => Response.json(body, { status, headers: { ...API_HEADERS } });
const log = (fields: Record<string, unknown>) => console.log(JSON.stringify({ event: 'match_request', ...fields }));

export async function POST(request: Request) {
  const started = Date.now();
  const env = process.env as Record<string, string | undefined>;
  if (!isAllowedOrigin(request, env)) return json({ error: 'This request is not allowed.' }, 403);
  const rate = checkCoachRateLimit(`match:${clientKey(request, env)}`);
  if (!rate.allowed) return json({ mode: 'keywords', fields: [] }, 429);
  let goal: string;
  try {
    goal = normalizeGoal((await readJsonBody(request) as { goal?: unknown })?.goal);
  } catch (error) {
    return json({ error: 'Send an interest to match.' }, error instanceof RequestError ? error.status : 400);
  }
  if (goal.length < 3) return json({ mode: 'keywords', fields: [] });

  const cached = cachedMatches(goal);
  if (cached) {
    log({ status: 200, mode: 'ai', cached: true, count: cached.length });
    return json({ mode: 'ai', fields: cached });
  }
  if (!modelEnabled(env) || !takeModelBudget(modelBudgetPerMinute(env))) {
    log({ status: 200, mode: 'keywords', skipped: modelEnabled(env) ? 'model_budget' : 'model_off' });
    return json({ mode: 'keywords', fields: [] });
  }
  const result = await askConfiguredModel(matchPrompt(goal, catalog), env);
  const fields = result.answer ? parseMatches(result.answer, catalog) : [];
  if (fields.length) rememberMatches(goal, fields);
  log({ status: 200, mode: fields.length ? 'ai' : 'keywords', ms: Date.now() - started, count: fields.length, providerErrors: result.errors });
  return json({ mode: fields.length ? 'ai' : 'keywords', fields });
}
