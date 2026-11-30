'use client';

import type { ChatMessage, ToolCallSummary } from '@/lib/types';
import clsx from 'clsx';
import { AlertTriangle, Check, CheckCheck, Clock, Globe, Headset, Loader2, MousePointerClick, ShieldAlert, X } from 'lucide-react';
import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { post } from '@/lib/api';
import { TOOL_LABEL, ms, time } from '@/lib/format';

function ToolChip({ t }: { t: ToolCallSummary }) {
  const Icon = t.tool.startsWith('browser') ? MousePointerClick : Globe;
  const tone =
    t.status === 'success' || t.status === 'cached'
      ? 'text-[var(--ok)]'
      : t.status === 'approval_required'
        ? 'text-[var(--warn)]'
        : t.status === 'running'
          ? 'text-[var(--muted)]'
          : 'text-[var(--err)]';
  return (
    <span
      title={t.summary ?? undefined}
      className="inline-flex items-center gap-1 rounded-full border border-[var(--border)] bg-[var(--panel-2)] px-2 py-0.5 text-[11px] text-[var(--muted)]"
    >
      <Icon className="size-3" aria-hidden />
      <span className="font-mono">{t.tool}</span>
      <span className={tone}>{t.status === 'success' ? '✓' : t.status === 'cached' ? 'cached' : t.status.replace('_', ' ')}</span>
      {t.duration_ms != null && <span>{ms(t.duration_ms)}</span>}
    </span>
  );
}

function ApprovalCard({ approval }: { approval: NonNullable<ChatMessage['metadata']['approval']> }) {
  const [busy, setBusy] = useState<'approve' | 'reject' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const decide = async (decision: 'approve' | 'reject') => {
    setBusy(decision);
    setError(null);
    try {
      await post(`/api/actions/${approval.action_id}`, { decision });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(null);
    }
  };
  const pending = approval.status === 'pending';
  return (
    <div className="mt-2 rounded-lg border border-[color-mix(in_srgb,var(--warn)_40%,transparent)] bg-[color-mix(in_srgb,var(--warn)_8%,transparent)] p-2.5 text-[13px]">
      <div className="flex items-start gap-2">
        <ShieldAlert className="mt-0.5 size-4 shrink-0 text-[var(--warn)]" aria-hidden />
        <div className="min-w-0">
          <div className="font-medium">Approval needed: <span className="font-mono text-[12px]">{approval.tool}</span></div>
          <div className="text-[var(--muted)]">{approval.reason}</div>
        </div>
      </div>
      {pending ? (
        <div className="mt-2 flex gap-2">
          <button
            onClick={() => decide('approve')}
            disabled={!!busy}
            className="inline-flex items-center gap-1 rounded-md bg-[var(--accent)] px-3 py-1 text-[13px] font-medium text-[var(--accent-text)] disabled:opacity-60"
          >
            {busy === 'approve' ? <Loader2 className="size-3.5 animate-spin" /> : <Check className="size-3.5" />} Approve
          </button>
          <button
            onClick={() => decide('reject')}
            disabled={!!busy}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] px-3 py-1 text-[13px] disabled:opacity-60"
          >
            {busy === 'reject' ? <Loader2 className="size-3.5 animate-spin" /> : <X className="size-3.5" />} Reject
          </button>
        </div>
      ) : (
        <div className="mt-1.5 text-[12px] font-medium capitalize text-[var(--muted)]">{approval.status}</div>
      )}
      {error && <div className="mt-1 text-[12px] text-[var(--err)]">{error}</div>}
    </div>
  );
}

export function MessageBubble({ m, tail }: { m: ChatMessage; tail: boolean }) {
  if (m.role === 'system' || m.role === 'tool') {
    return (
      <div className="my-1.5 flex justify-center px-6">
        <div className="max-w-[85%] rounded-lg bg-[var(--bubble-system)] px-3 py-1 text-center text-[12px] text-[var(--muted)] shadow-sm">
          {m.metadata.kind === 'approval_result' ? m.content.split('\n')[0] : m.content}
        </div>
      </div>
    );
  }

  const out = m.role === 'user';
  const meta = m.metadata ?? {};
  const streaming = meta.status === 'streaming';
  const failed = meta.status === 'error' || meta.status === 'interrupted';
  const handover = meta.kind === 'handover';
  const running = streaming && !out && !m.content;

  return (
    <div className={clsx('flex px-3 sm:px-[6%]', out ? 'justify-end' : 'justify-start', tail ? 'mt-2' : 'mt-0.5')}>
      <div
        className={clsx(
          'bubble max-w-[88%] rounded-lg px-2.5 pb-1.5 pt-1.5 sm:max-w-[72%]',
          out ? 'bubble-out bg-[var(--bubble-out)]' : 'bubble-in bg-[var(--bubble-in)]',
          tail && 'tail',
          tail && (out ? 'rounded-tr-none' : 'rounded-tl-none'),
          handover && 'ring-1 ring-[var(--mode-takeover)]',
        )}
      >
        {handover && (
          <div className="mb-1 flex items-center gap-1 text-[11px] font-medium text-[var(--mode-takeover)]">
            <Headset className="size-3.5" aria-hidden /> Human handover
          </div>
        )}
        {running ? (
          <div className="typing flex gap-1 px-1 py-2" aria-label="Assistant is typing">
            <span />
            <span />
            <span />
          </div>
        ) : out ? (
          <div className="prose-chat whitespace-pre-wrap">{m.content}</div>
        ) : (
          <div className="prose-chat">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{ a: ({ node: _n, ...props }) => <a {...props} target="_blank" rel="noreferrer noopener" /> }}
            >
              {m.content}
            </ReactMarkdown>
          </div>
        )}

        {!out && (meta.tool_calls?.length ?? 0) > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-1">
            {meta.tool_calls!.map((t) => (
              <ToolChip key={t.execution_id} t={t} />
            ))}
          </div>
        )}

        {!out && !streaming && (meta.sources?.length ?? 0) > 0 && (
          <details className="mt-1.5 text-[12px] text-[var(--muted)]">
            <summary className="cursor-pointer select-none">{meta.sources!.length} sources</summary>
            <ul className="mt-1 space-y-0.5">
              {meta.sources!.map((s) => (
                <li key={s} className="truncate">
                  <a href={s} target="_blank" rel="noreferrer noopener" className="text-[var(--link)] hover:underline">
                    {s.replace(/^https?:\/\/(www\.)?/, '')}
                  </a>
                </li>
              ))}
            </ul>
          </details>
        )}

        {meta.approval && <ApprovalCard approval={meta.approval} />}

        <div className="float-right ml-3 mt-1 flex translate-y-0.5 items-center gap-1 text-[11px] leading-none text-[var(--muted)]">
          {failed && (
            <span className="inline-flex items-center gap-0.5 text-[var(--err)]" title={meta.error}>
              <AlertTriangle className="size-3" aria-hidden /> {out ? 'not sent' : meta.status === 'interrupted' ? 'interrupted' : 'failed'}
            </span>
          )}
          <span>{time(m.created_at)}</span>
          {out &&
            (m.id.startsWith('local-') ? (
              meta.status === 'error' ? null : <Clock className="size-3" aria-label="sending" />
            ) : (
              <CheckCheck className="size-3.5 text-[#53bdeb]" aria-label="delivered" />
            ))}
        </div>
        <div className="clear-both" />
      </div>
    </div>
  );
}
