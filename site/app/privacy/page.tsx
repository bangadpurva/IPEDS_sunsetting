import Link from 'next/link';

export const metadata = { title: 'Privacy — Viascope', description: 'How Viascope handles browser data, Coach questions, and service logs.' };

export default function Privacy() { return <main>
  <header className="site-header"><Link className="brand v2-brand" href="/"><span className="brand-mark">V</span><span>viascope</span></Link><nav><Link href="/for-educators">For educators</Link><Link className="nav-cta" href="/explore">Open explorer</Link></nav></header>
  <article className="prose-page"><p className="eyebrow">Privacy · Updated December 27, 2026</p><h1>Explore without creating an account.</h1><p className="lead">Viascope is designed to help you investigate education paths without building a permanent learner profile.</p>
    <section><h2>What stays in your browser</h2><p>Your filters, location choice, comparison list, and shortlist are kept in your current browser session. Viascope does not create an account or intentionally store this information on its servers. It disappears when browser storage is cleared.</p></section>
    <section><h2>When you use the AI Coach or AI matching</h2><p>When AI features are switched on, what you type in “What are you curious about?” is sent to the configured AI provider, currently Hugging Face, to find fields that match your words. Your Coach question, the preferences you choose, and up to five visible field summaries may also be sent to draft an explanation. Viascope does not send your precise coordinates or the complete dataset. The app does not intentionally retain your Coach conversation, but the hosting service and model provider may keep routine security or service logs under their own policies.</p></section>
    <section><h2>Analytics and technical logs</h2><p>Viascope does not currently run its own advertising trackers or product analytics. The hosting service may process IP address, browser information, and request logs to deliver and protect the website. If Viascope adds analytics, this page will be updated before they are enabled.</p></section>
    <section><h2>Share carefully</h2><p>Do not enter Social Security numbers, student IDs, health information, immigration details, or other sensitive information. Viascope is an educational exploration tool—not an admissions, financial-aid, career-counseling, or student-record system.</p></section>
    <section><h2>Questions or concerns</h2><p>Report a privacy or data concern through the project’s <a href="https://github.com/bangadpurva/IPEDS_sunsetting/issues">public issue tracker</a>. Please do not include private personal information in an issue.</p></section>
    <p className="privacy-note">Viascope is a guide based on available public data and AI-assisted explanations. Verify important decisions with schools, official agencies, and qualified advisors.</p>
    <Link className="primary-link" href="/explore">Start exploring →</Link>
  </article>
</main> }
