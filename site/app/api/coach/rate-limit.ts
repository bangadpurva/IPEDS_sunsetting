const WINDOW_MS = 60_000;
const REQUEST_LIMIT = 10;
const buckets = new Map<string, { count: number; resetAt: number }>();

export function checkCoachRateLimit(key: string, now = Date.now()) {
  if (buckets.size > 1_000) for (const [id, bucket] of buckets) if (bucket.resetAt <= now) buckets.delete(id);
  const existing = buckets.get(key);
  if (!existing || existing.resetAt <= now) {
    buckets.set(key, { count: 1, resetAt: now + WINDOW_MS });
    return { allowed: true, remaining: REQUEST_LIMIT - 1, retryAfter: 0 };
  }
  if (existing.count >= REQUEST_LIMIT) return { allowed: false, remaining: 0, retryAfter: Math.max(1, Math.ceil((existing.resetAt - now) / 1_000)) };
  existing.count += 1;
  return { allowed: true, remaining: REQUEST_LIMIT - existing.count, retryAfter: 0 };
}

export function resetCoachRateLimits() { buckets.clear(); }
