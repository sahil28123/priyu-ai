'use client';

import { CircleCheck, CircleX, Headset, Loader2, Play } from 'lucide-react';
import { useState } from 'react';
import { post } from '@/lib/api';
import { MODE_META, TOOL_LABEL, ms, num, usd } from '@/lib/format';
import type { AgentView } from '@/lib/useAgent';
import { TrendChart } from './TrendChart';
import { Bar, Card, Dot, EmotionBars, Meter, ModeBadge, Stat } from './ui';

const STATUS_TEXT: Record<AgentView['status'], string> = {
  idle: 'Idle',
  analyzing: 'Analysing message',
  planning: 'Planning',
  tool: 'Running tool',
  generating: 'Generating',
  handover: 'Waiting for human',
  error: 'Error',
};

export function Overview({ view }: { view: AgentView }) {
  const { state, policy, settings, integrations: ig } = view;
  const latest = view.sentiment.at(-1);
  const classifier = latest?.details?.classifier;
  const t = settings.behaviour_thresholds;
  const m = view.last_metrics;
  const [resuming, setResuming] = useState(false);
  const pendingApprovals = state.pending_actions.filter((p) => p.status === 'pending');
  const lastChange = view.behaviour.at(-1);

  return (
    <div className="space-y-3">
      <Card>
        <div className="grid grid-cols-2 gap-3">
          <Stat
            label="Agent status"
            value={
              <span className="inline-flex items-center gap-1.5">
                {view.status !== 'idle' && view.status !== 'error' && view.status !== 'handover' && <Loader2 className="size-3.5 animate-spin" />}
                {STATUS_TEXT[view.status]}
              </span>
            }
            hint={view.active_tool ? `${view.active_tool}: ${TOOL_LABEL[view.active_tool] ?? ''}` : 'no active tool'}
          />
          <Stat label="Model" value={<span className="font-mono text-[13px]">{settings.llm_model}</span>} hint={`thinking: ${settings.thinking_level}`} />
        </div>
      </Card>

      <Card title="Emotional state" action={<ModeBadge mode={state.current_mode} />}>
        <div className="space-y-3">
          <Meter label="Frustration" value={state.frustration_score} mode={state.current_mode} ticks={[t.concerned, t.frustrated, t.angry, t.takeover]} />
          <Meter label="Urgency" value={state.urgency_score} mode={state.urgency_score >= 60 ? 'frustrated' : 'normal'} />
          {latest ? (
            <div className="rounded-lg bg-[var(--panel-2)] p-2.5">
              <div className="mb-1.5 flex items-baseline justify-between text-[12px]">
                <span>
                  Last message: <b className="capitalize">{latest.sentiment}</b>{' '}
                  <span className="text-[var(--muted)]">({(latest.confidence * 100).toFixed(0)}% confidence)</span>
                </span>
                <span className="text-[var(--muted)]">
                  {classifier?.source === 'fallback' ? 'lexicon fallback' : 'ONNX'} · {ms(classifier?.latencyMs)}
                </span>
              </div>
              {classifier && (
                <div className="space-y-1">
                  <Bar label="negative" value={classifier.scores.negative} color="var(--mode-angry)" />
                  <Bar label="neutral" value={classifier.scores.neutral} color="var(--muted)" />
                  <Bar label="positive" value={classifier.scores.positive} color="var(--mode-normal)" />
                </div>
              )}
              <div className="mb-1 mt-2.5 flex items-baseline justify-between text-[12px]">
                <span className="font-medium">Emotion signals</span>
                <span className="text-[var(--muted)]">e5-small · {ms(latest.details?.emotion_model?.latencyMs)}</span>
              </div>
              <EmotionBars scores={latest.details?.emotions} detected={latest.details?.detected_emotions} />
              {(latest.details?.signals?.length ?? 0) > 0 && (
                <ul className="mt-2 flex flex-wrap gap-1">
                  {latest.details!.signals!.map((s) => (
                    <li key={s} className="rounded-full border border-[var(--border)] px-2 py-0.5 text-[11px] text-[var(--muted)]">
                      {s}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <p className="text-[12px] text-[var(--muted)]">Send a message to see sentiment analysis.</p>
          )}
        </div>
      </Card>

      <Card title="Frustration trend">
        <TrendChart events={view.sentiment} thresholds={t} />
      </Card>

      <Card title="Behaviour policy">
        <div className="mb-2 flex flex-wrap items-center gap-2 text-[12px]">
          <ModeBadge mode={policy.mode} large />
          <span className="text-[var(--muted)]">
            {policy.response_style} · empathy {policy.empathy_level.replace('_', ' ')}
            {policy.max_response_words ? ` · ≤${policy.max_response_words} words` : ''}
          </span>
        </div>
        <ul className="grid grid-cols-2 gap-x-3 gap-y-1 text-[12px]">
          {(
            [
              ['Ask questions', policy.ask_questions],
              ['Repeat steps', policy.repeat_previous_steps],
              ['Prioritise resolution', policy.prioritize_resolution],
              ['Autonomous tools', policy.allow_autonomous_tools],
              ['Offer human', policy.offer_human_support],
              ['Human takeover', policy.human_takeover],
            ] as const
          ).map(([label, on]) => (
            <li key={label} className="flex items-center gap-1.5">
              {on ? <CircleCheck className="size-3.5 text-[var(--ok)]" aria-label="yes" /> : <CircleX className="size-3.5 text-[var(--muted)]" aria-label="no" />}
              {label}
            </li>
          ))}
        </ul>
        {lastChange && (
          <p className="mt-2 text-[11.5px] text-[var(--muted)]">
            Last change: {MODE_META[lastChange.previous_mode].label} → {MODE_META[lastChange.new_mode].label}. {lastChange.reason}
          </p>
        )}
      </Card>

      {state.human_takeover && (
        <Card title="Escalation" className="border-[var(--mode-takeover)]">
          <div className="mb-2 flex items-center gap-2 text-[13px] font-medium text-[var(--mode-takeover)]">
            <Headset className="size-4" /> Conversation needs a human
          </div>
          {state.handover_summary && <p className="whitespace-pre-wrap rounded-md bg-[var(--panel-2)] p-2 text-[12px]">{state.handover_summary}</p>}
          <button
            onClick={async () => {
              setResuming(true);
              await post('/api/conversation/resume').finally(() => setResuming(false));
            }}
            disabled={resuming}
            className="mt-2 inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-text)] disabled:opacity-60"
          >
            {resuming ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />} Resolve handover &amp; resume agent
          </button>
        </Card>
      )}

      <Card title="Last response (LLM)">
        {m ? (
          <div className="grid grid-cols-3 gap-3">
            <Stat label="Input tokens" value={num(m.usage.input_tokens)} hint={m.usage.cached_tokens ? `${num(m.usage.cached_tokens)} cached` : undefined} />
            <Stat label="Output tokens" value={num(m.usage.output_tokens)} hint={m.usage.thinking_tokens ? `+${num(m.usage.thinking_tokens)} thinking` : undefined} />
            <Stat label="Est. cost" value={usd(m.estimated_cost_usd)} hint={m.estimated_cost_usd === null ? 'no price set' : m.model} />
            <Stat label="First token" value={ms(m.time_to_first_token_ms)} />
            <Stat label="Total time" value={ms(m.total_duration_ms)} />
            <Stat label="Calls" value={`${m.llm_calls} LLM · ${m.tool_calls} tool`} />
          </div>
        ) : (
          <p className="text-[12px] text-[var(--muted)]">No responses generated yet.</p>
        )}
      </Card>

      {(pendingApprovals.length > 0 || state.failed_actions.length > 0) && (
        <Card title="Actions">
          {pendingApprovals.map((p) => (
            <div key={p.id} className="mb-1 text-[12px]">
              <span className="font-medium text-[var(--warn)]">Awaiting approval</span> · <span className="font-mono">{p.tool}</span>: {p.reason}
            </div>
          ))}
          {state.failed_actions.map((f) => (
            <div key={f.signature} className="mb-1 truncate text-[12px]" title={f.error}>
              <span className="font-medium text-[var(--err)]">Failed ×{f.count}</span> · <span className="font-mono">{f.tool}</span>: {f.error}
            </div>
          ))}
        </Card>
      )}

      <Card title="Memory">
        <div className="space-y-2 text-[12px]">
          <div>
            <div className="text-[var(--muted)]">Current task</div>
            <div>{state.current_task ?? '—'}</div>
          </div>
          <div>
            <div className="text-[var(--muted)]">Known facts (never re-asked)</div>
            {Object.keys(state.previously_provided_info).length ? (
              <dl className="grid grid-cols-[auto_1fr] gap-x-2">
                {Object.entries(state.previously_provided_info).map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="font-mono text-[11px] text-[var(--muted)]">{k}</dt>
                    <dd className="truncate" title={v}>{v}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <div>—</div>
            )}
          </div>
          <div>
            <div className="text-[var(--muted)]">Unresolved issues</div>
            {state.unresolved_issues.length ? (
              <ul className="list-disc pl-4">
                {state.unresolved_issues.map((i) => (
                  <li key={i.description}>{i.description}</li>
                ))}
              </ul>
            ) : (
              <div>—</div>
            )}
          </div>
          {view.conversation.summary && (
            <details>
              <summary className="cursor-pointer text-[var(--muted)]">Rolling summary</summary>
              <p className="mt-1 whitespace-pre-wrap">{view.conversation.summary}</p>
            </details>
          )}
        </div>
      </Card>

      <Card title="Integrations">
        <ul className="space-y-1.5 text-[12.5px]">
          <li>
            <div className="flex items-center gap-2">
              <Dot ok={ig.llm.configured} /> Gemini <span className="text-[var(--muted)]">{ig.llm.configured ? 'configured' : 'GEMINI_API_KEY missing'}</span>
            </div>
            {ig.llm.configured && (
              <ol className="ml-4 mt-1 space-y-0.5 text-[11.5px]">
                {[settings.llm_model, ...ig.llm.fallback_models.filter((m) => m !== settings.llm_model)].map((model, i) => {
                  const cool = ig.llm.cooling.find((c) => c.model === model);
                  return (
                    <li key={model} className="flex items-center gap-1.5">
                      <span className="w-12 text-[var(--muted)]">{i === 0 ? 'main' : `fallback ${i}`}</span>
                      <span className="font-mono">{model}</span>
                      {cool && (
                        <span className="text-[var(--warn)]" title={`until ${new Date(cool.cooling_until).toLocaleTimeString()}`}>
                          cooling down ({cool.reason})
                        </span>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}
          </li>
          <li className="flex items-center gap-2">
            <Dot ok={ig.firecrawl.configured && settings.tool_configuration.firecrawl.enabled} warn={ig.firecrawl.configured} /> Firecrawl{' '}
            <span className="text-[var(--muted)]">{!ig.firecrawl.configured ? 'FIRECRAWL_API_KEY missing' : settings.tool_configuration.firecrawl.enabled ? 'enabled' : 'disabled'}</span>
          </li>
          <li className="flex items-center gap-2">
            <Dot ok={ig.hyperbrowser.configured && settings.tool_configuration.hyperbrowser.enabled} warn={ig.hyperbrowser.configured} /> Hyperbrowser{' '}
            <span className="text-[var(--muted)]">{!ig.hyperbrowser.configured ? 'HYPERBROWSER_API_KEY missing' : settings.tool_configuration.hyperbrowser.enabled ? 'enabled' : 'disabled'}</span>
          </li>
          <li className="flex items-center gap-2">
            <Dot ok={ig.sentiment.ready} warn={!ig.sentiment.error} /> Sentiment (local ONNX){' '}
            <span className="truncate text-[var(--muted)]" title={ig.sentiment.error ?? undefined}>
              {ig.sentiment.error ? 'fallback: model failed to load' : ig.sentiment.ready ? 'ready' : 'loading'}
            </span>
          </li>
          <li className="flex items-center gap-2">
            <Dot ok={ig.emotion.ready} warn={!ig.emotion.error} /> Emotion model (local ONNX){' '}
            <span className="truncate text-[var(--muted)]" title={ig.emotion.error ?? undefined}>
              {ig.emotion.error ? 'unavailable' : ig.emotion.ready ? `ready${ig.emotion.metrics ? ` · held-out F1 ${ig.emotion.metrics.macro_f1}` : ''}` : 'loading'}
            </span>
          </li>
          <li className="flex items-center gap-2">
            <Dot ok={ig.storage === 'supabase'} warn /> Storage <span className="text-[var(--muted)]">{ig.storage === 'supabase' ? 'Supabase' : 'in-memory (not persistent)'}</span>
          </li>
        </ul>
      </Card>
    </div>
  );
}
