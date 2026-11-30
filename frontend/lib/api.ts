import type {
  AgentEvent,
  AgentSettings,
  AgentStatus,
  BehaviourEventRecord,
  BehaviourPolicy,
  ChatMessage,
  Conversation,
  ConversationState,
  LlmMetrics,
  SentimentEventRecord,
  ToolExecutionRecord,
} from '@/lib/types';

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:4000';
const TOKEN = process.env.NEXT_PUBLIC_API_TOKEN;

export interface Integrations {
  storage: 'supabase' | 'memory';
  llm: {
    provider: string;
    configured: boolean;
    model: string;
    memory_model: string;
    fallback_models: string[];
    cooling: { model: string; cooling_until: string; reason: string }[];
  };
  firecrawl: { configured: boolean; enabled: boolean };
  hyperbrowser: { configured: boolean; enabled: boolean };
  sentiment: { ready: boolean; error: string | null; model: string };
  emotion: { ready: boolean; error: string | null; model: string; metrics?: Record<string, number> | null };
}

export interface Bootstrap {
  conversation: Conversation;
  messages: ChatMessage[];
  has_more: boolean;
  state: ConversationState;
  policy: BehaviourPolicy;
  settings: AgentSettings;
  status: AgentStatus;
  active_tool: string | null;
  last_metrics: LlmMetrics | null;
  events: AgentEvent[];
  sentiment: SentimentEventRecord[];
  behaviour: BehaviourEventRecord[];
  tools: ToolExecutionRecord[];
  tool_catalog: { name: string; provider: string }[];
  integrations: Integrations;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: {
      ...(init.body ? { 'content-type': 'application/json' } : {}),
      ...(TOKEN ? { 'x-api-token': TOKEN } : {}),
      ...init.headers,
    },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((body as { error?: string }).error ?? `HTTP ${res.status}`);
  return body as T;
}

export const post = <T>(path: string, body: unknown = {}) => api<T>(path, { method: 'POST', body: JSON.stringify(body) });
export const put = <T>(path: string, body: unknown) => api<T>(path, { method: 'PUT', body: JSON.stringify(body) });

export function eventsUrl(): string {
  return `${API_URL}/api/events${TOKEN ? `?token=${encodeURIComponent(TOKEN)}` : ''}`;
}
