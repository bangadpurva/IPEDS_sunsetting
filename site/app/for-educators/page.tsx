import Link from 'next/link';

export const metadata = { title: 'Viascope for educators', description: 'A classroom-ready way for students to explore and explain education pathways using public evidence.' };

const practices = [
  ['Evidence literacy', 'Read education and labor-market signals with their dates, definitions, and limits visible.'],
  ['Tradeoff thinking', 'Compare multiple routes without treating a ranking or wage number as the answer.'],
  ['Better questions', 'Turn a broad interest into specific questions for programs, advisors, and employers.'],
];

export default function ForEducators() { return <main className="educator-page">
  <a className="skip-link" href="#educator-main">Skip to main content</a>
  <header className="site-header"><Link className="brand v2-brand" href="/"><span className="brand-mark">V</span><span>viascope</span></Link><nav><Link href="/methodology">Evidence</Link><Link className="nav-cta" href="/explore">Try student view</Link></nav></header>
  <section className="educator-hero" id="educator-main"><div><p className="audience-line">For classrooms, advising, and career exploration</p><h1>Help students explain—not just choose—their next step.</h1><p>Viascope connects fields of study, career signals, and institutions in one guided workspace. Students use public evidence to build a shortlist, notice tradeoffs, and leave with better questions.</p><div className="educator-actions"><Link className="educator-primary" href="/explore">Try the activity <span>→</span></Link><a href="#pilot">Plan a class pilot</a></div></div><aside><b>A 25-minute classroom activity</b><ol><li><span>01</span>Explore one interest in the student’s own words.</li><li><span>02</span>Compare three fields and the evidence behind them.</li><li><span>03</span>Defend a shortlist—and name what is still unknown.</li></ol><p>No account required. No hidden ranking.</p></aside></section>
  <section className="educator-practice"><div><p>What students practice</p><h2>A decision process they can reuse.</h2></div><div>{practices.map(([title,body],index)=><article key={title}><span>0{index+1}</span><h3>{title}</h3><p>{body}</p></article>)}</div></section>
  <section className="educator-boundaries"><div><h2>Designed for inquiry, not prediction.</h2><p>Viascope can organize evidence and help a learner reason through it. It cannot know whether a school will admit them, what aid they will receive, or whether a career will fit their life.</p><Link href="/methodology">Review the methodology and data limits →</Link></div><dl><div><dt>Built from</dt><dd>IPEDS education data and BLS workforce projections</dd></div><div><dt>AI’s role</dt><dd>Explain visible evidence and ask clarifying questions</dd></div><div><dt>Human’s role</dt><dd>Interpret fit, verify details, and make the decision</dd></div></dl></section>
  <section className="educator-pilot" id="pilot"><div><p>Start small</p><h2>Run one class. Learn what students need.</h2><p>Invite students to complete the activity individually or in pairs, then discuss which evidence changed their thinking and which questions Viascope could not answer.</p></div><div><h3>A practical pilot</h3><ul><li>10 minutes to explore and shortlist</li><li>10 minutes to compare evidence</li><li>5 minutes to write one decision and two open questions</li><li>Anonymous feedback at the end</li></ul><Link href="/explore">Open Viascope for your class <span>→</span></Link></div></section>
  <footer><Link className="brand v2-brand" href="/"><span className="brand-mark">V</span><span>viascope</span></Link><p>Public evidence. Better questions. Human decisions.</p><div><Link href="/methodology">Methodology</Link><Link href="/privacy">Privacy</Link></div></footer>
</main> }
