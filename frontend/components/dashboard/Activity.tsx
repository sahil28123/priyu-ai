'use client';

import clsx from 'clsx';
import { ExternalLink } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { clock, ms } from '@/lib/format';
import type { AgentView } from '@/lib/useAgent';
import { Json } from './ui';

const LEVEL_COLOR = { info: 'var(--muted)', warn: 'var(--warn)', error: 'var(--err)' } as const;

export function Timeline({ view }: { view: AgentView }) {
  const [filter, setFilter] = useState<'all' | 'tools' | 'warnings'>('all');
  const end = useRef<HTMLDivElement>(null);
  const events = view.events.filter(
    (e) =>
      e.label &&
      (filter === 'all' || (filter === 'tools' ? e.type.startsWith('tool.') : e.level === 'warn' || e.level === 'error')),
  );

  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' });
  }, [events.length]);

  return (
    <div>
      <div className="sticky top-0 z-10 mb-2 flex gap-1 bg-[var(--panel-2)] py-1" role="tablist" aria-label="Filter events">
        {(['all', 'tools', 'warnings'] as const).map((f) => (
          <button
            key={f}
            role="tab"
            aria-selected={filter === f}
            onClick={() => setFilter(f)}
            className={clsx('rounded-full px-2.5 py-0.5 text-[12px] capitalize', filter === f ? 'bg-[var(--accent)] text-[var(--accent-text)]' : 'border border-[var(--border)]')}
          >
            {f}
          </button>
        ))}
      </div>
      {events.length === 0 ? (
        <p className="py-6 text-center text-[12px] text-[var(--muted)]">No events yet.</p>
      ) : (
        <ol className="space-y-0.5 font-mono text-[11.5px]">
          {events.map((e) => (
            <li key={e.id} className="grid grid-cols-[58px_1fr_auto] gap-2 rounded px-1 py-0.5 hover:bg-[var(--panel)]">
              <time className="text-[var(--muted)]">{clock(e.at)}</time>
              <span className="min-w-0 break-words" style={{ color: e.level && e.level !== 'info' ? LEVEL_COLOR[e.level] : undefined }}>
                {e.label}
              </span>
              <span className="text-[var(--muted)]">{e.duration_ms != null ? ms(e.duration_ms) : ''}</span>
            </li>
          ))}
        </ol>
      )}
      <div ref={end} />
    </div>
  );
}

const STATUS_COLOR: Record<string, string> = {
  success: 'var(--ok)',
  cached: 'var(--ok)',
  running: 'var(--muted)',
  approval_required: 'var(--warn)',
  blocked: 'var(--warn)',
  error: 'var(--err)',
  timeout: 'var(--err)',
};

export function Tools({ view }: { view: AgentView }) {
  const tools = view.tools.slice().reverse();
  const providerOf = (name: string) => view.tool_catalog.find((t) => t.name === name)?.provider ?? '';
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2 text-[12px]">
        {(['firecrawl', 'hyperbrowser'] as const).map((p) => {
          const runs = view.tools.filter((t) => providerOf(t.tool_name) === p);
          const failed = runs.filter((t) => t.status === 'error' || t.status === 'timeout').length;
          const done = runs.filter((t) => t.execution_duration_ms != null);
          const avg = done.length ? done.reduce((n, t) => n + (t.execution_duration_ms ?? 0), 0) / done.length : null;
          const active = runs.some((t) => t.status === 'running');
          return (
            <div key={p} className="rounded-lg border border-[var(--border)] bg-[var(--panel)] p-2">
              <div className="flex items-center justify-between font-medium capitalize">
                {p}
                <span className="text-[11px] font-normal" style={{ color: active ? 'var(--accent)' : 'var(--muted)' }}>
                  {active ? 'running' : view.integrations[p].configured ? 'ready' : 'not configured'}
                </span>
              </div>
              <div className="text-[var(--muted)]">
                {runs.length} runs · {failed} failed · avg {ms(avg)}
              </div>
            </div>
          );
        })}
      </div>
      {tools.length === 0 ? (
        <p className="py-6 text-center text-[12px] text-[var(--muted)]">No tool executions yet.</p>
      ) : (
        <ul className="space-y-1.5">
          {tools.map((t) => {
            const out = t.output as { data?: Record<string, unknown>; sources?: string[]; preview?: string } | null;
            const live = (out?.data?.live_url as string | undefined) ?? undefined;
            const shot = out?.data?.screenshot_url as string | undefined;
            return (
              <li key={t.id}>
                <details className="rounded-lg border border-[var(--border)] bg-[var(--panel)]">
                  <summary className="flex cursor-pointer items-center gap-2 px-2.5 py-1.5 text-[12px]">
                    <span className="size-2 shrink-0 rounded-full" style={{ background: STATUS_COLOR[t.status] }} aria-hidden />
                    <span className="font-mono">{t.tool_name}</span>
                    <span className="text-[var(--muted)]">{t.status.replace('_', ' ')}</span>
                    <span className="ml-auto text-[var(--muted)]">
                      {ms(t.execution_duration_ms)} · {clock(t.created_at)}
                    </span>
                  </summary>
                  <div className="space-y-2 border-t border-[var(--border)] p-2.5 text-[12px]">
                    {t.error && <div className="text-[var(--err)]">{t.error}</div>}
                    {live && (
                      <a href={live} target="_blank" rel="noreferrer noopener" className="inline-flex items-center gap-1 text-[var(--link)]">
                        Watch live browser <ExternalLink className="size-3" />
                      </a>
                    )}
                    {shot && <img src={shot} alt="Browser screenshot" className="rounded border border-[var(--border)]" />}
                    <div>
                      <div className="mb-0.5 text-[var(--muted)]">Input</div>
                      <Json value={t.input} />
                    </div>
                    {out && (
                      <div>
                        <div className="mb-0.5 text-[var(--muted)]">Output</div>
                        {out.preview && <pre className="scroll-thin mb-1 max-h-40 overflow-auto whitespace-pre-wrap rounded-md bg-[var(--panel-2)] p-2 text-[11px]">{out.preview}</pre>}
                        {out.data && <Json value={out.data} />}
                      </div>
                    )}
                  </div>
                </details>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
