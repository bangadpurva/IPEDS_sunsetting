import type { CoachEvidence } from './coach.ts';

// Overconfident language. "Guarantee" is allowed when it is negated ("this is not a
// guarantee", "we can't guarantee"), because that is the cautious phrasing we want.
const NEGATION = /\b(?:not|no|never|cannot|can't|can’t|isn't|isn’t|won't|won’t)(?: a| an)? $/i;
function unnegatedGuarantee(answer: string) {
  return [...answer.matchAll(/\bguarantee(?:d|s)?\b/gi)].some(match => !NEGATION.test(answer.slice(Math.max(0, (match.index ?? 0) - 16), match.index)));
}
const unsafe = [
  /definitely (?:will|is)/i,
  /you will (?:get|earn|be admitted|succeed)/i,
  /best choice for you/i,
  /no risk/i,
];
const unsupportedProgramClaims = [
  /\b(?:offers?|provides?|has) (?:an? )?online program/i,
  /\byou can finish (?:it|the program)? ?in\b/i,
  /\bwithin (?:your|the) \$?[\d,]+ budget\b/i,
];
// The Coach never needs to send learners elsewhere. A link, address or markup in a model
// answer is the usual sign of a prompt-injection attempt, so the answer falls back to rules.
const linksOrContacts = [/https?:\/\//i, /\bwww\.[a-z0-9-]+\./i, /[\w.+-]+@[\w-]+\.[a-z]{2,}/i, /<\/?[a-z][^>]*>/i];

const STOP = new Set(['and', 'related', 'sciences', 'science', 'studies', 'general', 'other', 'programs', 'services', 'technologies', 'technology', 'support']);

const EDUCATION_TERMS = /\b(?:field|program|degree|credential|certificate|college|school|career|occupation|job|study|studies|major|completions?)\b/i;

function topicTokens(evidence: CoachEvidence[]): string[] {
  return evidence
    .flatMap(item => item.field.toLowerCase().split(/[^a-z]+/))
    .filter(token => token.length > 3 && !STOP.has(token));
}

export function verifyCoachAnswer(answer: string, evidence: CoachEvidence[]) {
  const allowed = new Set(
    evidence
      .flatMap(e => [e.jobGrowth, e.programChange])
      .filter((n): n is number => typeof n === 'number')
      .map(n => Math.abs(n).toFixed(1)),
  );
  const percentages = [...answer.matchAll(/[+-]?(\d+(?:\.\d+)?)%/g)].map(m => Number(m[1]).toFixed(1));
  const issues: string[] = [];
  if (percentages.some(value => !allowed.has(value))) issues.push('unsupported_numeric_claim');
  if (unsupportedProgramClaims.some(pattern => pattern.test(answer))) issues.push('unsupported_program_claim');
  if (unnegatedGuarantee(answer) || unsafe.some(pattern => pattern.test(answer))) issues.push('unsafe_confidence');
  if (linksOrContacts.some(pattern => pattern.test(answer))) issues.push('link_or_contact');
  if (answer.length > 2500) issues.push('excessive_length');
  if (!answer.trim()) issues.push('empty_answer');
  // When the page supplied evidence, a generated answer must talk about at least one of
  // those fields. This keeps the paid model from being used as a general-purpose chatbot.
  // Only checked when nothing else failed, so the issue list stays focused on the main problem.
  const tokens = topicTokens(evidence);
  const lower = answer.toLowerCase();
  if (!issues.length && tokens.length && !tokens.some(token => lower.includes(token)) && !EDUCATION_TERMS.test(answer)) issues.push('off_topic');
  return { passed: issues.length === 0, issues };
}
