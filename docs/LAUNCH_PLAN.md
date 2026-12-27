# Viascope launch plan

This is the path from the current private pilot to a public site. Steps marked **Owner** need
a decision, an account, or a payment from the project owner.

## 1. What runs in production

| Part | Folder | Runs where | Needed for launch |
|---|---|---|---|
| Public website and Coach API | `site/` | Edge host (Cloudflare Workers via vinext) | Yes |
| Legacy Python app and API | `app/`, `web/`, `Dockerfile` | Any container host | No; keep for research demos |
| Research pipeline and data enrichment | `ipeds_bls_projections.py`, `app/ipeds_connect/scorecard.py`, `onet.py` | Your computer or a scheduled job, offline | Only when refreshing data |

The website reads pre-built JSON from `site/public/data/`. Refresh data offline with
`python app/build_student_data.py`, commit the regenerated files, and redeploy.

## 2. Hosting options

| Option | Monthly cost | Notes |
|---|---:|---|
| Keep the current Sites host (`*.chatgpt.site`) | No new cost | Already deployed privately. Fastest route: switch it to public after review. Check its terms and custom-domain support before promoting widely. |
| Cloudflare Workers Free | $0 | 100,000 requests a day, 10 ms CPU per request. Fine for a pilot and early launch. |
| Cloudflare Workers Paid | $5 minimum | 10 million requests and 30 million CPU ms a month included; no bandwidth charges. Move here if traffic or CPU limits are reached. |

Prices are from Cloudflare's Workers pricing page, read December 27, 2026.

## 3. AI Coach costs

The Coach works with no AI key at all (rules mode). AI-assisted answers are optional.

- Hugging Face PRO is $9 a month and includes $2 of inference credits; usage beyond that is
  pay-as-you-go at the provider's rate (Hugging Face pricing page, December 2026).
- Every request is capped at 400 output tokens.
- `COACH_LLM_MAX_PER_MINUTE` (default 30) caps paid calls per server instance; after that the
  Coach answers in rules mode.
- `COACH_LLM_ENABLED=0` turns off all paid calls immediately without a redeploy of code.
- **Owner:** set a billing alert or prepaid credit limit at the model provider.

## 4. Domain

- **Owner:** choose a name and buy it. Cloudflare Registrar sells at the registry's wholesale
  price with no markup (a `.com` is usually around $10 to $12 a year; its search shows the
  exact price).
- After purchase: add the domain to the Worker as a custom domain, update `metadataBase` in
  `site/app/layout.tsx`, and add the new origin to `ALLOWED_ORIGINS` only if the site is also
  served from another hostname.

## 5. Secrets to set in the host (names only)

| Name | Required | Purpose |
|---|---|---|
| `HF_TOKEN` | Optional | Hugging Face key for AI-assisted Coach answers |
| `HF_MODEL` | Optional | Model id; default `openai/gpt-oss-120b:fastest` |
| `OPENAI_API_KEY` | Optional | Alternative AI provider |
| `COACH_LLM_ENABLED` | Optional | `0` to switch AI off |
| `COACH_LLM_MAX_PER_MINUTE` | Optional | Paid-call cap per instance |
| `COLLEGE_SCORECARD_API_KEY` | Offline only | Refreshing college cost and outcome data |
| `ONET_API_KEY` | Offline only | Refreshing occupation details |
| `BLS_API_KEY` | Offline only | Higher BLS rate limits when refreshing |

Do not set `OLLAMA_BASE_URL` in production. Never prefix a key with `NEXT_PUBLIC_`.

## 6. Monitoring

- Uptime: point a free uptime monitor at `GET /api/health` (returns `ok` and whether the Coach
  is AI-assisted or rules-only; no secrets).
- Logs: each Coach request writes one JSON line (`event: coach_request`) with status, mode,
  latency, provider error codes and guardrail issue names. It never logs the learner's question,
  profile, IP address, or the answer, which matches the privacy page.
- Alert when `guardrailIssues` or `providerErrors` rise sharply, or `skipped: model_budget`
  appears often (budget too low or abuse).
- **Owner, at scale:** add a Cloudflare rate-limiting rule on `/api/coach` (for example 10
  requests per minute per IP). The in-code limits are per instance and best-effort.

## 7. Go-live checklist

1. CI is green on the release branch (tests, Coach evaluation, lint, build, dependency audit).
2. **Owner:** choose host, budget and domain.
3. **Owner:** set secrets in the host.
4. Deploy to a preview URL; check `/api/health`, the explorer, the Coach in rules and AI modes,
   and the response headers.
5. Manual screen-reader and phone check (still open from the public-launch checklist).
6. **Owner:** approve going public. Then switch the site to public and connect the domain.
