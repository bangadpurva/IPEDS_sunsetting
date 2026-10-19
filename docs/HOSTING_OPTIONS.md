# Low-cost hosting options for Viascope

## Recommendation

Keep the current hosted Site for the professor pilot because it is already deployed and avoids migration work. Keep it private during review, then switch it to public when the owner approves. If Viascope needs an independent host or custom infrastructure, Cloudflare is the closest technical fit because the current build already targets a Cloudflare Worker.

## Options

| Option | Starting cost | Fit for Viascope | Watch-outs |
|---|---:|---|---|
| Current Sites host | Already active | Fastest route to a pilot; no migration | Confirm product/billing terms before broad use; custom-domain options may differ |
| Cloudflare Workers | Free; paid plan starts at $5/month | Best independent fit for the current edge build; no paid egress on the paid plan | AI inference is billed separately; use a platform-level rate limit at scale |
| Vercel Hobby | Free for personal projects | Strong Next.js workflow | Hobby is described for personal projects; review plan terms before institutional/commercial use |
| Netlify Free / Personal | Free / $9 per month | Straightforward web hosting with a hard free-plan limit | Functions and the Vinext adapter need validation after migration |
| Render | Free test tier; paid service for production | Useful if returning to the Python server architecture | Free services sleep after inactivity and are explicitly not for production |

## Costs outside hosting

- **AI:** Hugging Face inference is separate from website hosting. Set a small monthly cap and keep deterministic rules mode as the fallback.
- **Domain:** Usually an annual registrar charge if a custom domain is desired.
- **Monitoring:** Begin with free uptime/error tiers; avoid collecting raw learner prompts.
- **Data:** IPEDS and BLS source data are public. Scheduled refresh compute should be run offline and can remain inexpensive at this scale.
