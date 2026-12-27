// Request checks for the public Coach endpoint. No imports, so tests can load it directly.

export const MAX_BODY_BYTES = 16_384;

export class RequestError extends Error {
  status: number;
  constructor(message: string, status = 400) {
    super(message);
    this.status = status;
  }
}

type Env = Record<string, string | undefined>;

/**
 * Identify the caller for rate limiting. Cloudflare sets cf-connecting-ip and visitors
 * cannot forge it. X-Forwarded-For can be forged, so it is only used when the operator says
 * a trusted proxy sets it (TRUST_PROXY=1).
 */
export function clientKey(request: Request, env: Env = {}): string {
  const cf = request.headers.get('cf-connecting-ip')?.trim();
  if (cf) return cf;
  if (['1', 'true', 'yes'].includes(String(env.TRUST_PROXY || '').toLowerCase())) {
    const forwarded = request.headers.get('x-forwarded-for')?.split(',')[0]?.trim();
    if (forwarded) return forwarded;
  }
  return 'shared-anonymous';
}

/**
 * Browsers always send Origin on cross-site POSTs. Refusing other origins stops another
 * website from spending this site's model budget through its visitors' browsers.
 * Requests without Origin (server-to-server, curl) are still rate limited.
 */
export function isAllowedOrigin(request: Request, env: Env = {}): boolean {
  const origin = request.headers.get('origin');
  if (!origin) return true;
  let originHost: string;
  try {
    originHost = new URL(origin).host;
  } catch {
    return false;
  }
  const ownHost = new URL(request.url).host;
  const extra = String(env.ALLOWED_ORIGINS || '')
    .split(',')
    .map(value => value.trim())
    .filter(Boolean)
    .map(value => {
      try { return new URL(value).host; } catch { return value; }
    });
  return originHost === ownHost || extra.includes(originHost);
}

/** Read a small JSON body without trusting Content-Length. */
export async function readJsonBody(request: Request, maxBytes = MAX_BODY_BYTES): Promise<unknown> {
  const type = request.headers.get('content-type') || '';
  if (!type.toLowerCase().includes('application/json')) throw new RequestError('Send the question as JSON.', 415);
  const declared = Number(request.headers.get('content-length') || '0');
  if (declared > maxBytes) throw new RequestError('That request is too large.', 413);
  const text = await request.text();
  if (new TextEncoder().encode(text).length > maxBytes) throw new RequestError('That request is too large.', 413);
  try {
    return JSON.parse(text);
  } catch {
    throw new RequestError('Send a question to the coach.', 400);
  }
}

export const API_HEADERS = {
  'cache-control': 'no-store',
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
} as const;
