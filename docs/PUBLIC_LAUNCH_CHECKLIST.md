# Viascope public-launch checklist

## Implemented

- Responsive landing page, explorer, methodology, privacy, and educator pilot page.
- IPEDS and BLS evidence with visible source periods and limitations.
- Rules-first Coach with optional Hugging Face enhancement and factual/overconfidence guardrails.
- No-account route and institution comparison, location search, and export/decision actions.
- Search metadata, social preview, robots, sitemap, baseline security headers, and Coach request throttling.
- Automated data, API, Coach, evaluation, lint, and production-build checks.
- Reproducible data refresh workflow and freshness metadata for new annual releases.

## Decisions before broad public promotion

- Change the hosted Site from private to public after the owner reviews the release candidate.
- Choose whether to keep the current `chatgpt.site` address or connect a memorable custom domain.
- Confirm a modest Hugging Face usage budget and set alerts; rules mode remains the no-cost fallback.
- Add privacy-preserving uptime/error monitoring without storing raw Coach prompts.
- Run a human screen-reader and mobile-device check in addition to automated checks.
- Ask a professor, advisor, and small student group to complete the pilot and record usability findings.
- Obtain an appropriate privacy/legal review before institutional adoption or collection of student data.

## Pilot release criterion

A learner can start with an interest, narrow the evidence, compare three fields and three institutions, ask the Coach a grounded question, and explain both the next route to investigate and the data limitations—without creating an account.
