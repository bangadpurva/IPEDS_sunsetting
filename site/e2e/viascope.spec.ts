import { test, expect, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import { readFileSync } from 'node:fs';

type Program = { cip2: number; cip2_name: string; awlevel_name: string; bls_occupational_growth: number | null; bls_annual_openings_mapped: number | null };
const programs: Program[] = JSON.parse(readFileSync(new URL('../public/data/programs.json', import.meta.url), 'utf8')).programs;
const institutions = JSON.parse(readFileSync(new URL('../public/data/dimensions.json', import.meta.url), 'utf8')).institution_trends as Array<{ unitid: number | string; cip2: number | string; awlevel_name: string }>;
const occupations = JSON.parse(readFileSync(new URL('../public/data/occupations.json', import.meta.url), 'utf8')).by_cip2 as Record<string, Array<{ title: string; median_wage: number | null; growth: number | null }>>;
const pct = (v: number | null) => (v == null ? 'Not available' : `${v > 0 ? '+' : ''}${v.toFixed(1)}%`);
const usd = (v: number | null) => (v == null ? 'Not available' : new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(v));

const PAGES = ['/', '/explore', '/explore?goal=nursing', '/methodology', '/privacy', '/for-educators'];

function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  page.on('pageerror', err => errors.push(String(err)));
  return errors;
}

async function noHorizontalOverflow(page: Page) {
  const { scroll, width } = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, width: window.innerWidth }));
  expect(scroll, `page is ${scroll}px wide on a ${width}px screen`).toBeLessThanOrEqual(width + 1);
}

async function startExploring(page: Page, goal: string) {
  await page.goto(`/explore?goal=${encodeURIComponent(goal)}`);
  await expect(page.locator('.field-row').first()).toBeVisible();
}

for (const path of PAGES) {
  test(`page ${path} loads cleanly, fits the screen and passes accessibility checks`, async ({ page }, info) => {
    const errors = watchErrors(page);
    const response = await page.goto(path);
    expect(response?.status()).toBe(200);
    await expect(page.locator('h1').first()).toBeVisible();
    if (path.startsWith('/explore')) await page.waitForLoadState('networkidle');
    await noHorizontalOverflow(page);
    const name = `${info.project.name}${path.replace(/[/?=]/g, '_') || '_home'}`;
    await page.screenshot({ path: `test-results/screens/${name}.png`, fullPage: true });
    const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
    const serious = axe.violations.filter(v => v.impact === 'serious' || v.impact === 'critical');
    for (const v of serious) console.log(`AXE ${info.project.name} ${path} ${v.impact} ${v.id}: ${v.nodes.length} element(s) — ${v.help}`);
    expect(errors, 'browser console errors').toEqual([]);
    expect(serious.map(v => v.id), 'serious accessibility problems').toEqual([]);
  });
}

test('every link on every page works', async ({ page, request }, info) => {
  test.skip(info.project.name !== 'desktop', 'links are the same on every screen size');
  const seen = new Map<string, number>();
  for (const path of PAGES) {
    await page.goto(path);
    const hrefs = await page.$$eval('a[href]', as => as.map(a => (a as HTMLAnchorElement).href));
    for (const href of hrefs) {
      if (seen.has(href) || href.startsWith('mailto:')) continue;
      const url = new URL(href);
      if (url.hash && url.origin + url.pathname === new URL(page.url()).origin + new URL(page.url()).pathname) {
        const id = decodeURIComponent(url.hash.slice(1));
        seen.set(href, (await page.locator(`[id="${id}"]`).count()) ? 200 : 404);
        continue;
      }
      const res = await request.get(href, { maxRedirects: 5, failOnStatusCode: false, timeout: 20_000 }).catch(() => null);
      seen.set(href, res ? res.status() : 0);
    }
  }
  for (const [href, status] of seen) console.log(`LINK ${status} ${href}`);
  // bls.gov and collegescorecard.ed.gov refuse automated requests with 403; those pages
  // were checked by hand on 2026-12-27. Any other 4xx/5xx or network failure is a broken link.
  const botBlocked = new Set(['www.bls.gov', 'collegescorecard.ed.gov']);
  const broken = [...seen].filter(([href, status]) => status === 0 || (status >= 400 && !(status === 403 && botBlocked.has(new URL(href).hostname))));
  expect(broken).toEqual([]);
});

test('home search takes a learner to matching fields', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('What are you curious about?').fill('nursing');
  await page.getByRole('button', { name: /Show me the paths/ }).click();
  await expect(page).toHaveURL(/\/explore\?goal=nursing/);
  await expect(page.getByRole('heading', { level: 1 })).toContainText('nursing');
  await expect(page.locator('.field-row .path-name b').first()).toContainText(/Health/);
});

for (const [goal, expected] of [['nursing', 'Health Professions'], ['biology', 'Biological & Biomedical Sciences'], ['software', 'Computer & Information Sciences'], ['teaching', 'Education'], ['welding', 'Precision Production']]) {
  test(`typing "${goal}" puts ${expected} first`, async ({ page }) => {
    await startExploring(page, goal);
    await expect(page.locator('.field-row .path-name b').first()).toHaveText(expected);
  });
}

test('field results show the same numbers as the source data', async ({ page }) => {
  await startExploring(page, 'computer');
  const rows = page.locator('.field-row');
  const count = await rows.count();
  expect(count).toBeGreaterThan(0);
  for (let i = 0; i < count; i++) {
    const row = rows.nth(i);
    const name = (await row.locator('.path-name b').innerText()).trim();
    expect(name, 'IPEDS all-program totals must not appear as a field').not.toBe('Unknown/Other');
    const growth = (await row.locator('.field-summary > div').nth(2).locator('b').innerText()).trim();
    const allowed = programs.filter(p => p.cip2_name === name).map(p => pct(p.bls_occupational_growth));
    expect(allowed, `${name} growth ${growth}`).toContain(growth);
  }
});

test('explorer controls: work style, evidence, shortlist, comparison and export', async ({ page }) => {
  await page.goto('/explore');
  await expect(page.getByText('One idea is enough.')).toBeVisible();
  const help = page.getByRole('button', { name: /Help people/ });
  await help.click();
  await expect(help).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.field-row').first()).toBeVisible();

  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  await expect(page.getByRole('heading', { name: 'Why this field appeared' })).toBeVisible();
  await expect(page.getByText(/help people/i).first()).toBeVisible();

  const add = page.getByRole('button', { name: '+ Shortlist' });
  for (let i = 0; i < 3; i++) await add.first().click();
  await expect(page.getByLabel('Your shortlist')).toContainText('3 of 3 routes');
  if (await add.count()) await expect(add.first()).toBeDisabled();
  await expect(page.getByRole('heading', { name: 'Compare your shortlist' })).toBeVisible();

  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download comparison' }).click();
  const download = await downloadPromise;
  const text = readFileSync(await download.path(), 'utf8');
  expect(text).toContain('Projected job growth');
  expect(text).not.toMatch(/Not available%|\d\.\d{3,}%/);

  await page.getByRole('button', { name: 'Remove from shortlist' }).first().click();
  await expect(page.getByLabel('Your shortlist')).toContainText('2 of 3 routes');

  await page.getByRole('button', { name: 'Clear all answers' }).click();
  await expect(page.getByText('One idea is enough.')).toBeVisible();
});

test('credential filter only shows that credential', async ({ page }) => {
  await startExploring(page, 'business');
  await page.getByText('Refine your results').click();
  await page.getByLabel('Credential level').selectOption("Master's degree");
  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  const routes = await page.locator('.credential-routes li > span').allInnerTexts();
  expect(routes.length).toBeGreaterThan(0);
  for (const r of routes) expect(r).toBe("Master's degree");
});

test('careers tab matches BLS figures in the data', async ({ page }) => {
  await startExploring(page, 'computer');
  await page.getByRole('tab', { name: /Careers & wages/ }).click();
  const rows = page.locator('.career-table article');
  await expect(rows.first()).toBeVisible();
  const all = Object.values(occupations).flat();
  const n = Math.min(await rows.count(), 10);
  for (let i = 0; i < n; i++) {
    const title = (await rows.nth(i).locator('b').first().innerText()).trim();
    const wage = (await rows.nth(i).locator('strong').innerText()).trim();
    const match = all.find(o => o.title === title);
    expect(match, title).toBeTruthy();
    expect(wage, title).toBe(usd(match!.median_wage));
  }
});

test('college tab: cost filter, school comparison and distance from a ZIP code', async ({ page }) => {
  await startExploring(page, 'health');
  await page.getByRole('tab', { name: /College programs/ }).click();
  const rows = page.locator('.college-table > article');
  await expect(rows.first()).toBeVisible();
  const prices = await rows.locator('div:nth-child(3) b').allInnerTexts();
  expect(prices.some(p => p.startsWith('$')), 'at least one school shows an average net price').toBe(true);

  await page.getByText('Refine your results').click();
  await page.getByLabel('Maximum average annual net price').selectOption('20000');
  const filtered = await rows.locator('div:nth-child(3) b').allInnerTexts();
  for (const p of filtered) expect(Number(p.replace(/[$,]/g, '')), p).toBeLessThanOrEqual(20000);
  await page.getByLabel('Maximum average annual net price').selectOption('Any price');

  const compare = page.getByRole('button', { name: '+ Compare' });
  await compare.nth(0).click();
  await compare.nth(0).click();
  await expect(page.getByRole('heading', { name: 'Review the same questions side by side' })).toBeVisible();

  await page.getByLabel('ZIP code or city and state').fill('48201');
  await page.getByRole('button', { name: 'Find', exact: true }).click();
  await expect(page.getByText(/Searching from/)).toContainText('Detroit, MI');
  const distances = await page.locator('.college-table > article small').allInnerTexts();
  for (const d of distances) {
    const m = d.match(/([\d,]+) miles away/);
    if (m) expect(Number(m[1].replace(/,/g, ''))).toBeLessThanOrEqual(100);
  }

  await page.getByLabel('ZIP code or city and state').fill('not a place');
  await page.getByRole('button', { name: 'Find', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('5-digit ZIP');
});

test('coach answers a starter question with grounded, cautious text', async ({ page }) => {
  await startExploring(page, 'nursing');
  await page.getByRole('button', { name: /Ask the Viascope Coach/ }).click();
  await page.getByRole('button', { name: 'I need an online program under $20,000 in 2 years.' }).click();
  const answer = page.locator('.coach-messages article.coach').last();
  await expect(answer).toContainText(/rules mode|AI-assisted/);
  await expect(answer).toContainText(/not a prediction|verify/i);
  await expect(page.locator('.coach-profile')).toContainText('$20,000');
  await page.getByLabel('Question for the Viascope Coach').fill('Which of these has more openings?');
  await page.getByRole('button', { name: 'Ask', exact: true }).click();
  await expect(page.locator('.coach-messages article.you').last()).toContainText('more openings');
});

test('coach API refuses other websites and wrong methods', async ({ request }, info) => {
  test.skip(info.project.name !== 'desktop');
  const cross = await request.post('/api/coach', { headers: { origin: 'https://evil.example', 'content-type': 'application/json' }, data: { message: 'hi' } });
  expect(cross.status()).toBe(403);
  const get = await request.get('/api/coach');
  expect(get.status()).toBe(405);
  const ok = await request.post('/api/coach', { data: { message: 'help', evidence: [{ field: 'Health Professions', jobGrowth: 6.2 }] } });
  expect(ok.status()).toBe(200);
  expect(ok.headers()['cache-control']).toContain('no-store');
  const health = await (await request.get('/api/health')).json();
  expect(health.ok).toBe(true);
});

test('unknown pages return a helpful 404', async ({ page }) => {
  const response = await page.goto('/this-page-does-not-exist');
  expect(response?.status()).toBe(404);
  await expect(page.locator('body')).toContainText(/not found|404/i);
});

test('program and job direction uses the annualized comparison', async ({ page }) => {
  await startExploring(page, 'nursing');
  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  const direction = page.locator('dt', { hasText: 'Program and job direction' }).locator('xpath=following-sibling::dd');
  await expect(direction).toContainText(/In step|growing faster than jobs|growing slower than jobs|Not enough data/);
  await expect(direction).not.toContainText(/Misaligned|Strong|Moderate|Weak/);
});

test('AI matching puts the fields the AI picks first and explains why', async ({ page }) => {
  await page.route('**/api/match', route => route.fulfill({ json: { mode: 'ai', fields: [{ cip2: 47, reason: 'You enjoy fixing engines and machines.' }, { cip2: 51, reason: 'You want to help people stay healthy.' }] } }));
  await startExploring(page, 'I like fixing cars and helping people');
  await expect(page.locator('.field-row .path-name b').first()).toHaveText('Mechanic & Repair Technologies');
  await expect(page.getByText('Matched by meaning with AI', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  await expect(page.getByText('AI match: You enjoy fixing engines and machines.')).toBeVisible();
});

test('if AI matching fails, keyword matching still works', async ({ page }) => {
  await page.route('**/api/match', route => route.fulfill({ status: 500, body: 'error' }));
  await startExploring(page, 'nursing');
  await page.waitForTimeout(1200);
  await expect(page.locator('.field-row .path-name b').first()).toHaveText('Health Professions');
});

test('graduate earnings from College Scorecard appear when outcome data is present', async ({ page }) => {
  const credentials = [...new Set(programs.map(p => p.awlevel_name))];
  const byField = Object.fromEntries(credentials.map(c => [`51|${c}`, { median_earnings_1yr: 61234, median_debt: 23000, programs_reporting: 900 }]));
  await page.route('**/data/outcomes.json', route => route.fulfill({ json: { by_field: byField, by_school: {} } }));
  await startExploring(page, 'nursing');
  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  const earnings = page.locator('dt', { hasText: 'Graduates’ earnings, 1 year after' }).first().locator('xpath=following-sibling::dd');
  await expect(earnings).toContainText('$61,234');
});

test('a school with several programs in a field shows the range of graduate earnings', async ({ page }) => {
  const bySchool: Record<string, Array<{ credential: string; median_earnings_1yr: number; median_debt: number }>> = {};
  for (const i of institutions) {
    (bySchool[`${i.unitid}|${Number(i.cip2)}`] ??= []).push(
      { credential: i.awlevel_name, median_earnings_1yr: 41000, median_debt: 12000 },
      { credential: i.awlevel_name, median_earnings_1yr: 52000, median_debt: 18000 },
    );
  }
  await page.route('**/data/outcomes.json', route => route.fulfill({ json: { by_field: { x: { median_earnings_1yr: 1, median_debt: 1, programs_reporting: 1 } }, by_school: bySchool } }));
  await startExploring(page, 'health');
  await page.getByRole('tab', { name: /College programs/ }).click();
  await expect(page.locator('.college-table > article').first()).toContainText('graduates earn $41,000 to $52,000 across 2 programs a year after');
});

test('without outcome data the explorer still works and hides the earnings rows', async ({ page }) => {
  await page.route('**/data/outcomes.json', route => route.fulfill({ status: 404, body: '' }));
  await startExploring(page, 'nursing');
  await page.getByRole('button', { name: 'Why this field?' }).first().click();
  await expect(page.getByRole('heading', { name: 'What the evidence says' })).toBeVisible();
  await expect(page.locator('dt', { hasText: 'Graduates’ earnings, 1 year after' })).toHaveCount(0);
});
