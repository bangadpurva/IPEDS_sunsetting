// Best-effort, per-instance limits. On Cloudflare each isolate keeps its own counters, so
// these slow down abuse but are not a hard cap; pair them with a platform rate-limit rule
// and a spending limit at the model provider (see docs/LAUNCH_PLAN.md).
const WINDOW_MS = 60_000;
const REQUEST_LIMIT = 10;
const MAX_TRACKED_CLIENTS = 1_000;
const buckets = new Map<string, { count: number; resetAt: number }>();
let modelWindow = { count: 0, resetAt: 0 };

export function checkCoachRateLimit(key: string, now = Date.now()) {
  if (buckets.size > MAX_TRACKED_CLIENTS) {
    for (const [id, bucket] of buckets) if (bucket.resetAt <= now) buckets.delete(id);
    // Still too many live clients: drop the oldest entries so memory stays bounded.
    while (buckets.size > MAX_TRACKED_CLIENTS) buckets.delete(buckets.keys().next().value as string);
  }
  const existing = buckets.get(key);
  if (!existing || existing.resetAt <= now) {
    buckets.set(key, { count: 1, resetAt: now + WINDOW_MS });
    return { allowed: true, remaining: REQUEST_LIMIT - 1, retryAfter: 0 };
  }
  if (existing.count >= REQUEST_LIMIT) return { allowed: false, remaining: 0, retryAfter: Math.max(1, Math.ceil((existing.resetAt - now) / 1_000)) };
  existing.count += 1;
  return { allowed: true, remaining: REQUEST_LIMIT - existing.count, retryAfter: 0 };
}

/**
 * Shared budget for paid model calls across all visitors on this instance. When it is used
 * up, the Coach keeps answering in rules mode instead of calling the model.
 */
export function takeModelBudget(limitPerMinute: number, now = Date.now()) {
  if (limitPerMinute <= 0) return false;
  if (modelWindow.resetAt <= now) modelWindow = { count: 0, resetAt: now + WINDOW_MS };
  if (modelWindow.count >= limitPerMinute) return false;
  modelWindow.count += 1;
  return true;
}

export function resetCoachRateLimits() {
  buckets.clear();
  modelWindow = { count: 0, resetAt: 0 };
}
