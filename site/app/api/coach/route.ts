import { modelPrompt, normalizeCoachRequest, rulesResponse } from './coach.ts';
import { extractLearnerProfile, nextProfileQuestion } from './profile.ts';
import { verifyCoachAnswer } from './guardrail.ts';
import { checkCoachRateLimit, takeModelBudget } from './rate-limit.ts';
import { askConfiguredModel, modelBudgetPerMinute, modelEnabled } from './providers.ts';
import { API_HEADERS, RequestError, clientKey, isAllowedOrigin, readJsonBody } from './security.ts';

const env = () => process.env as Record<string, string | undefined>;

// One structured line per request for the host's log viewer. It never includes the
// learner's question, profile, IP address, or the model's answer.
function logEvent(fields: Record<string, unknown>) {
  console.log(JSON.stringify({ event: 'coach_request', ...fields }));
}

const json = (body: unknown, status = 200, extra: Record<string, string> = {}) =>
  Response.json(body, { status, headers: { ...API_HEADERS, ...extra } });

export async function POST(request: Request) {
  const started = Date.now();
  const settings = env();
  if (!isAllowedOrigin(request, settings)) {
    logEvent({ status: 403, reason: 'origin' });
    return json({ error: 'This request is not allowed.' }, 403);
  }
  const rate = checkCoachRateLimit(clientKey(request, settings));
  if (!rate.allowed) {
    logEvent({ status: 429, reason: 'client_rate_limit' });
    return json({ error: 'Please wait a moment before asking the Coach again.' }, 429, { 'retry-after': String(rate.retryAfter) });
  }
  let input: ReturnType<typeof normalizeCoachRequest>;
  try {
    input = normalizeCoachRequest(await readJsonBody(request));
  } catch (error) {
    const status = error instanceof RequestError ? error.status : 400;
    const message = error instanceof RequestError || (error instanceof Error && error.message === 'Send a question to the coach.') ? error.message : 'Send a question to the coach.';
    logEvent({ status, reason: 'invalid_request' });
    return json({ error: message }, status);
  }

  const fallback = rulesResponse(input);
  const profile = extractLearnerProfile(input.message, input.profile);
  const grounded = { ...fallback, nextQuestion: nextProfileQuestion(profile) };
  const evidence = input.evidence || [];
  let providerErrors: string[] = [];
  let guardrailIssues: string[] = [];
  let skipped: string | null = null;

  if (!modelEnabled(settings)) skipped = 'model_off';
  else if (!takeModelBudget(modelBudgetPerMinute(settings))) skipped = 'model_budget';
  else {
    const result = await askConfiguredModel(modelPrompt(input, grounded, profile), settings);
    providerErrors = result.errors;
    if (result.answer !== null) {
      const verification = verifyCoachAnswer(result.answer, evidence);
      if (verification.passed) {
        logEvent({ status: 200, mode: result.mode, ms: Date.now() - started, providerErrors });
        return json({ ...grounded, answer: result.answer, mode: result.mode, profile, verification });
      }
      guardrailIssues = verification.issues;
    }
  }

  logEvent({ status: 200, mode: 'rules', ms: Date.now() - started, skipped, providerErrors, guardrailIssues });
  return json({ ...grounded, mode: 'rules', profile, verification: verifyCoachAnswer(grounded.answer, evidence) });
}

export function GET() {
  return json({ error: 'Use POST to ask the Coach.' }, 405, { allow: 'POST' });
}
