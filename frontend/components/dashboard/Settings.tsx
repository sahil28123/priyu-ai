'use client';

import type { AgentSettings, BehaviourThresholds, ThinkingLevel } from '@/lib/types';
import { Loader2, Save, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { post, put } from '@/lib/api';
import type { AgentView } from '@/lib/useAgent';
import { Card } from './ui';

const input =
  'w-full rounded-md border border-[var(--border)] bg-[var(--panel-2)] px-2 py-1 text-[12.5px] outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]';

export function Settings({ view }: { view: AgentView }) {
  const [draft, setDraft] = useState<AgentSettings>(view.settings);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);

  useEffect(() => setDraft(view.settings), [view.settings]);

  const setT = (k: keyof BehaviourThresholds, v: number) => setDraft((d) => ({ ...d, behaviour_thresholds: { ...d.behaviour_thresholds, [k]: v } }));
  const tc = draft.tool_configuration;

  const save = async () => {
    setSaving(true);
    setMessage(null);
    try {
      await put('/api/settings', {
        llm_model: draft.llm_model,
        memory_model: draft.memory_model,
        thinking_level: draft.thinking_level,
        behaviour_thresholds: draft.behaviour_thresholds,
        tool_configuration: draft.tool_configuration,
        model_pricing: draft.model_pricing,
      });
      setMessage({ ok: true, text: 'Saved. Applies from the next message.' });
    } catch (err) {
      setMessage({ ok: false, text: (err as Error).message });
    } finally {
      setSaving(false);
    }
  };

  const clear = async () => {
    setClearing(true);
    try {
      await post('/api/conversation/clear');
    } finally {
      setClearing(false);
      setConfirmClear(false);
    }
  };

  const price = draft.model_pricing[draft.llm_model];

  return (
    <div className="space-y-3">
      <Card title="Model (Gemini)">
        <div className="grid grid-cols-2 gap-2 text-[12px]">
          <label className="col-span-2 flex flex-col gap-1">
            <span className="text-[var(--muted)]">Main model</span>
            <input className={input} list="models" value={draft.llm_model} onChange={(e) => setDraft({ ...draft, llm_model: e.target.value })} />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[var(--muted)]">Memory / summary model</span>
            <input className={input} list="models" value={draft.memory_model} onChange={(e) => setDraft({ ...draft, memory_model: e.target.value })} />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[var(--muted)]">Thinking level</span>
            <select className={input} value={draft.thinking_level} onChange={(e) => setDraft({ ...draft, thinking_level: e.target.value as ThinkingLevel })}>
              {['minimal', 'low', 'medium', 'high'].map((l) => (
                <option key={l}>{l}</option>
              ))}
            </select>
          </label>
          <datalist id="models">
            {Object.keys(draft.model_pricing).map((m) => (
              <option key={m} value={m} />
            ))}
          </datalist>
          <div className="col-span-2 text-[11.5px] text-[var(--muted)]">
            Fallback chain (from <code>LLM_FALLBACK_MODELS</code>): <span className="font-mono">{view.integrations.llm.fallback_models.join(' → ') || 'none'}</span>
          </div>
          <p className="col-span-2 text-[11.5px] text-[var(--muted)]">
            {price ? `Pricing: $${price.input} in / $${price.output} out per 1M tokens.` : 'No price configured for this model: cost will show n/a.'}
          </p>
        </div>
      </Card>

      <Card title="Behaviour thresholds">
        <div className="grid grid-cols-3 gap-2 text-[12px]">
          {(['concerned', 'frustrated', 'angry', 'takeover', 'hysteresis', 'min_messages_in_mode'] as const).map((k) => (
            <label key={k} className="flex flex-col gap-1">
              <span className="truncate text-[var(--muted)]">{k === 'min_messages_in_mode' ? 'min dwell (msgs)' : k}</span>
              <input type="number" className={input} value={draft.behaviour_thresholds[k]} onChange={(e) => setT(k, Number(e.target.value))} />
            </label>
          ))}
        </div>
        <p className="mt-2 text-[11.5px] text-[var(--muted)]">
          Modes escalate immediately and step down one level once the score falls {draft.behaviour_thresholds.hysteresis} points below the entry threshold. Score-driven takeover only happens from Angry; explicit human requests always trigger it.
        </p>
      </Card>

      <Card title="Tools">
        <div className="space-y-2 text-[12px]">
          {(['firecrawl', 'hyperbrowser'] as const).map((p) => (
            <div key={p} className="flex items-center gap-2">
              <label className="flex flex-1 items-center gap-2 capitalize">
                <input
                  type="checkbox"
                  checked={tc[p].enabled}
                  onChange={(e) => setDraft({ ...draft, tool_configuration: { ...tc, [p]: { ...tc[p], enabled: e.target.checked } } })}
                  className="accent-[var(--accent)]"
                />
                {p}
                {!view.integrations[p].configured && <span className="normal-case text-[var(--muted)]">(API key missing)</span>}
              </label>
            </div>
          ))}
          <label className="flex items-center justify-between gap-2">
            <span className="text-[var(--muted)]">Max tool rounds per reply</span>
            <input
              type="number"
              min={0}
              max={12}
              className={`${input} w-20`}
              value={tc.max_tool_steps}
              onChange={(e) => setDraft({ ...draft, tool_configuration: { ...tc, max_tool_steps: Number(e.target.value) } })}
            />
          </label>
        </div>
      </Card>

      <div className="flex items-center gap-2">
        <button onClick={save} disabled={saving} className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-text)] disabled:opacity-60">
          {saving ? <Loader2 className="size-3.5 animate-spin" /> : <Save className="size-3.5" />} Save settings
        </button>
        {message && <span className="text-[12px]" style={{ color: message.ok ? 'var(--ok)' : 'var(--err)' }}>{message.text}</span>}
      </div>

      <Card title="Developer" className="border-[color-mix(in_srgb,var(--err)_35%,var(--border))]">
        <p className="mb-2 text-[12px] text-[var(--muted)]">
          Wipes all messages, sentiment history, tool logs and state. The conversation id stays the same. Storage: <b>{view.integrations.storage}</b>.
        </p>
        {confirmClear ? (
          <div className="flex gap-2">
            <button onClick={clear} disabled={clearing} className="inline-flex items-center gap-1.5 rounded-md bg-[var(--err)] px-3 py-1.5 text-[12.5px] font-medium text-white disabled:opacity-60">
              {clearing ? <Loader2 className="size-3.5 animate-spin" /> : <Trash2 className="size-3.5" />} Yes, clear everything
            </button>
            <button onClick={() => setConfirmClear(false)} className="rounded-md border border-[var(--border)] px-3 py-1.5 text-[12.5px]">
              Cancel
            </button>
          </div>
        ) : (
          <button onClick={() => setConfirmClear(true)} className="inline-flex items-center gap-1.5 rounded-md border border-[var(--err)] px-3 py-1.5 text-[12.5px] text-[var(--err)]">
            <Trash2 className="size-3.5" /> Clear conversation
          </button>
        )}
      </Card>
    </div>
  );
}
