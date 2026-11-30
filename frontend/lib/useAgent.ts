'use client';

import type {
  AgentEvent,
  BehaviourEventRecord,
  BehaviourPolicy,
  ChatMessage,
  ConversationState,
  LlmMetrics,
  SentimentEventRecord,
  ToolExecutionRecord,
} from '@/lib/types';
import { useCallback, useEffect, useReducer, useRef } from 'react';
import { api, eventsUrl, post, type Bootstrap } from './api';

export type Connection = 'connecting' | 'open' | 'reconnecting';

export interface AgentView extends Bootstrap {
  connection: Connection;
  loadingOlder: boolean;
}

type Action =
  | { type: 'bootstrap'; data: Bootstrap }
  | { type: 'event'; event: AgentEvent }
  | { type: 'optimistic'; message: ChatMessage }
  | { type: 'send-failed'; clientId: string; error: string }
  | { type: 'older'; messages: ChatMessage[]; has_more: boolean }
  | { type: 'loading-older' }
  | { type: 'connection'; value: Connection };

const MAX_EVENTS = 600;

function upsertMessage(list: ChatMessage[], m: ChatMessage): ChatMessage[] {
  const i = list.findIndex((x) => x.id === m.id || (m.client_message_id && x.client_message_id === m.client_message_id));
  if (i === -1) return [...list, m];
  const next = list.slice();
  next[i] = m;
  return next;
}

function upsertTool(list: ToolExecutionRecord[], id: string, patch: Partial<ToolExecutionRecord>): ToolExecutionRecord[] {
  const i = list.findIndex((t) => t.id === id);
  if (i === -1) {
    const created: ToolExecutionRecord = {
      id,
      conversation_id: '',
      message_id: null,
      tool_name: '',
      input: null,
      output: null,
      status: 'running',
      execution_duration_ms: null,
      error: null,
      created_at: new Date().toISOString(),
      ...patch,
    };
    return [...list, created].slice(-80);
  }
  const next = list.slice();
  next[i] = { ...next[i], ...patch };
  return next;
}

function reduceEvent(s: AgentView, e: AgentEvent): AgentView {
  const d = e.data;
  let next: AgentView = e.label ? { ...s, events: [...s.events, e].slice(-MAX_EVENTS) } : s;
  switch (e.type) {
    case 'message.created':
    case 'message.updated':
      return { ...next, messages: upsertMessage(next.messages, d as ChatMessage) };
    case 'message.delta':
      return {
        ...next,
        messages: next.messages.map((m) => (m.id === d.id ? { ...m, content: m.content + d.delta } : m)),
      };
    case 'sentiment.analyzed':
      return { ...next, sentiment: [...next.sentiment, d as SentimentEventRecord].slice(-120) };
    case 'behaviour.changed':
      return d.new_mode ? { ...next, behaviour: [...next.behaviour, d as BehaviourEventRecord].slice(-60) } : next;
    case 'behaviour.policy':
      return { ...next, policy: d.policy as BehaviourPolicy };
    case 'state.updated':
      return { ...next, state: d as ConversationState };
    case 'agent.status':
      return d.status ? { ...next, status: d.status, active_tool: d.active_tool ?? null } : next;
    case 'tool.started':
      return {
        ...next,
        active_tool: d.tool,
        tools: upsertTool(next.tools, d.execution_id, { tool_name: d.tool, input: d.input, status: 'running', created_at: e.at }),
      };
    case 'tool.finished':
      return {
        ...next,
        tools: upsertTool(next.tools, d.execution_id, {
          tool_name: d.tool,
          status: d.status,
          output: d.output,
          error: d.error ?? null,
          execution_duration_ms: e.duration_ms ?? null,
        }),
      };
    case 'llm.metrics':
      return d.partial ? next : { ...next, last_metrics: d as LlmMetrics };
    case 'settings.updated':
      return { ...next, settings: d };
    default:
      return next;
  }
}

function reducer(s: AgentView | null, a: Action): AgentView | null {
  if (a.type === 'bootstrap') return { ...a.data, connection: s?.connection ?? 'connecting', loadingOlder: false };
  if (!s) return s;
  switch (a.type) {
    case 'event':
      return reduceEvent(s, a.event);
    case 'optimistic':
      return { ...s, messages: [...s.messages, a.message] };
    case 'send-failed':
      return {
        ...s,
        messages: s.messages.map((m) =>
          m.client_message_id === a.clientId ? { ...m, metadata: { ...m.metadata, status: 'error', error: a.error } } : m,
        ),
      };
    case 'loading-older':
      return { ...s, loadingOlder: true };
    case 'older':
      return { ...s, messages: [...a.messages.filter((m) => !s.messages.some((x) => x.id === m.id)), ...s.messages], has_more: a.has_more, loadingOlder: false };
    case 'connection':
      return { ...s, connection: a.value };
  }
}

/** Single source of UI state: bootstrap snapshot + live SSE runtime events. */
export function useAgent() {
  const [view, dispatch] = useReducer(reducer, null);
  const errorRef = useRef<string | null>(null);

  const load = useCallback(async () => {
    try {
      dispatch({ type: 'bootstrap', data: await api<Bootstrap>('/api/bootstrap') });
      errorRef.current = null;
    } catch (err) {
      errorRef.current = (err as Error).message;
      throw err;
    }
  }, []);

  useEffect(() => {
    let es: EventSource | null = null;
    let disposed = false;
    let hadError = false;

    const connect = () => {
      es = new EventSource(eventsUrl());
      es.onopen = () => {
        dispatch({ type: 'connection', value: 'open' });
        // Resync after a drop so nothing emitted while disconnected is missed.
        if (hadError) void load().catch(() => undefined);
        hadError = false;
      };
      es.onmessage = (msg) => {
        const event = JSON.parse(msg.data) as AgentEvent & { type: string };
        if ((event.type as string) === 'hello') return;
        if (event.type === 'conversation.cleared') return void load().catch(() => undefined);
        dispatch({ type: 'event', event });
      };
      es.onerror = () => {
        hadError = true;
        dispatch({ type: 'connection', value: 'reconnecting' });
      };
    };

    load()
      .catch(() => undefined)
      .finally(() => !disposed && connect());
    return () => {
      disposed = true;
      es?.close();
    };
  }, [load]);

  const send = useCallback(
    async (text: string) => {
      if (!view) return;
      const clientId = crypto.randomUUID();
      dispatch({
        type: 'optimistic',
        message: {
          id: `local-${clientId}`,
          conversation_id: view.conversation.id,
          role: 'user',
          content: text,
          metadata: { status: 'streaming' },
          client_message_id: clientId,
          created_at: new Date().toISOString(),
        },
      });
      // Retry with the same client id: the server deduplicates, so a retry can't double-post.
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const { message } = await post<{ message: ChatMessage }>('/api/messages', { text, client_message_id: clientId });
          dispatch({ type: 'event', event: { id: message.id, type: 'message.updated', data: message, at: message.created_at } });
          return;
        } catch (err) {
          if (attempt === 2) dispatch({ type: 'send-failed', clientId, error: (err as Error).message });
          else await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
        }
      }
    },
    [view],
  );

  const loadOlder = useCallback(async () => {
    if (!view?.has_more || view.loadingOlder) return;
    const oldest = view.messages.find((m) => !m.id.startsWith('local-'));
    if (!oldest) return;
    dispatch({ type: 'loading-older' });
    const res = await api<{ messages: ChatMessage[]; has_more: boolean }>(`/api/messages?before=${encodeURIComponent(oldest.created_at)}&limit=50`);
    dispatch({ type: 'older', ...res });
  }, [view]);

  return { view, send, loadOlder, reload: load, error: errorRef.current };
}
