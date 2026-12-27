// Optional model providers for the Coach. Each one is tried in turn; a failure in one
// (a local Ollama URL that is unreachable in production, a provider outage) moves on to
// the next instead of skipping the rest. Error details are kept out of responses.

type Env = Record<string, string | undefined>;
type Prompt = { instructions: string; input: string };
export type ProviderName = 'ollama' | 'huggingface' | 'openai';
type ModelResponse = { output_text?: unknown; output?: Array<{ content?: Array<{ type?: string; text?: string }> }>; message?: { content?: string } };

const TIMEOUT_MS = 20_000;
const MAX_OUTPUT_TOKENS = 400;

function extractResponseText(data: ModelResponse): string {
  if (typeof data.output_text === 'string') return data.output_text;
  return (data.output || []).flatMap(item => item.content || []).find(item => item.type === 'output_text')?.text || '';
}

export function configuredProviders(env: Env): ProviderName[] {
  const list: ProviderName[] = [];
  if (env.OLLAMA_BASE_URL) list.push('ollama');
  if (env.HF_TOKEN) list.push('huggingface');
  if (env.OPENAI_API_KEY) list.push('openai');
  return list;
}

export function modelEnabled(env: Env): boolean {
  return !['0', 'false', 'no', 'off'].includes(String(env.COACH_LLM_ENABLED ?? '1').toLowerCase()) && configuredProviders(env).length > 0;
}

export function modelBudgetPerMinute(env: Env): number {
  const value = Number(env.COACH_LLM_MAX_PER_MINUTE ?? 30);
  return Number.isFinite(value) && value >= 0 ? Math.floor(value) : 30;
}

async function callProvider(name: ProviderName, prompt: Prompt, env: Env): Promise<string> {
  const messages = [{ role: 'system', content: prompt.instructions }, { role: 'user', content: prompt.input }];
  const signal = AbortSignal.timeout(TIMEOUT_MS);
  if (name === 'ollama') {
    const base = String(env.OLLAMA_BASE_URL).replace(/\/$/, '');
    const response = await fetch(`${base}/api/chat`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model: env.OLLAMA_MODEL || 'qwen2.5:7b', stream: false, options: { num_predict: MAX_OUTPUT_TOKENS }, messages }), signal });
    if (!response.ok) throw new Error(`ollama_http_${response.status}`);
    const data = await response.json() as ModelResponse;
    return data?.message?.content || '';
  }
  if (name === 'huggingface') {
    // Hugging Face's router speaks the OpenAI chat-completions format.
    const response = await fetch('https://router.huggingface.co/v1/chat/completions', { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${env.HF_TOKEN}` }, body: JSON.stringify({ model: env.HF_MODEL || 'openai/gpt-oss-120b:fastest', messages, max_tokens: MAX_OUTPUT_TOKENS, temperature: 0.2 }), signal });
    if (!response.ok) throw new Error(`huggingface_http_${response.status}`);
    const data = await response.json() as { choices?: Array<{ message?: { content?: string } }> };
    return data.choices?.[0]?.message?.content || '';
  }
  const base = (env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, '');
  const response = await fetch(`${base}/responses`, { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${env.OPENAI_API_KEY}` }, body: JSON.stringify({ model: env.OPENAI_MODEL || 'gpt-5-mini', input: messages, max_output_tokens: MAX_OUTPUT_TOKENS }), signal });
  if (!response.ok) throw new Error(`openai_http_${response.status}`);
  return extractResponseText(await response.json() as ModelResponse);
}

export async function askConfiguredModel(prompt: Prompt, env: Env): Promise<{ answer: string; mode: ProviderName; errors: string[] } | { answer: null; errors: string[] }> {
  const errors: string[] = [];
  for (const name of configuredProviders(env)) {
    try {
      const answer = (await callProvider(name, prompt, env)).trim();
      if (answer) return { answer, mode: name, errors };
      errors.push(`${name}_empty`);
    } catch (error) {
      const label = error instanceof Error && /^[a-z]+_http_\d+$/.test(error.message) ? error.message : error instanceof Error && error.name === 'TimeoutError' ? `${name}_timeout` : `${name}_error`;
      errors.push(label);
    }
  }
  return { answer: null, errors };
}
