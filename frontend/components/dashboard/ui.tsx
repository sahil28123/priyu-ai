'use client';

import type { BehaviourMode } from '@/lib/types';
import clsx from 'clsx';
import type { ReactNode } from 'react';
import { MODE_META } from '@/lib/format';

export function Card({ title, action, children, className }: { title?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={clsx('rounded-xl border border-[var(--border)] bg-[var(--panel)] p-3', className)}>
      {(title || action) && (
        <div className="mb-2 flex items-center justify-between gap-2">
          {title && <h3 className="text-[12px] font-semibold uppercase tracking-wide text-[var(--muted)]">{title}</h3>}
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="truncate text-[11.5px] text-[var(--muted)]">{label}</div>
      <div className="truncate text-[15px] font-semibold tabular-nums">{value}</div>
      {hint && <div className="truncate text-[11px] text-[var(--muted)]">{hint}</div>}
    </div>
  );
}

export function ModeBadge({ mode, large }: { mode: BehaviourMode; large?: boolean }) {
  const m = MODE_META[mode];
  return (
    <span
      className={clsx('inline-flex items-center gap-1.5 rounded-full font-semibold', large ? 'px-3 py-1 text-[14px]' : 'px-2 py-0.5 text-[11.5px]')}
      style={{ color: m.color, background: m.bg }}
    >
      <span className="size-2 rounded-full" style={{ background: m.color }} aria-hidden />
      {m.label}
    </span>
  );
}

/** Severity meter: fill in the current mode's color on a lighter track of the same hue, with threshold ticks. */
export function Meter({ label, value, mode, ticks = [] }: { label: string; value: number; mode: BehaviourMode; ticks?: number[] }) {
  const m = MODE_META[mode];
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-[12px] text-[var(--muted)]">{label}</span>
        <span className="text-[15px] font-semibold tabular-nums">{Math.round(value)}<span className="text-[11px] font-normal text-[var(--muted)]"> / 100</span></span>
      </div>
      <div
        className="relative h-2.5 overflow-hidden rounded-full"
        style={{ background: m.bg }}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value)}
        aria-label={label}
      >
        <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.max(2, value)}%`, background: m.color }} />
        {ticks.map((t) => (
          <span key={t} className="absolute top-0 h-full w-[2px] bg-[var(--panel)]" style={{ left: `${t}%` }} aria-hidden />
        ))}
      </div>
    </div>
  );
}

export function Bar({ label, value, color = 'var(--accent)' }: { label: string; value: number; color?: string }) {
  return (
    <div className="flex items-center gap-2 text-[12px]">
      <span className="w-16 shrink-0 text-[var(--muted)]">{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--panel-2)]">
        <div className="h-full rounded-full" style={{ width: `${Math.round(value * 100)}%`, background: color }} />
      </div>
      <span className="w-9 text-right tabular-nums">{(value * 100).toFixed(0)}%</span>
    </div>
  );
}

export function Dot({ ok, warn }: { ok: boolean; warn?: boolean }) {
  return <span className="inline-block size-2 rounded-full" style={{ background: ok ? 'var(--ok)' : warn ? 'var(--warn)' : 'var(--err)' }} aria-hidden />;
}

export function Json({ value }: { value: unknown }) {
  return (
    <pre className="scroll-thin max-h-56 overflow-auto rounded-md bg-[var(--panel-2)] p-2 text-[11px] leading-snug">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

const EMOTION_ORDER = ['human_request', 'anger', 'frustration', 'urgency', 'escalation', 'confusion', 'sarcasm', 'satisfaction'];

/** Emotion model scores: every signal as a bar; detected ones (above their threshold) are highlighted. */
export function EmotionBars({ scores, detected }: { scores?: Record<string, number>; detected?: string[] }) {
  if (!scores || Object.keys(scores).length === 0) return <p className="text-[12px] text-[var(--muted)]">Emotion model unavailable for this message.</p>;
  return (
    <div className="space-y-1">
      {EMOTION_ORDER.filter((e) => e in scores).map((e) => {
        const on = detected?.includes(e);
        return (
          <div key={e} className="flex items-center gap-2 text-[12px]">
            <span className={clsx('w-24 shrink-0 truncate', on ? 'font-semibold' : 'text-[var(--muted)]')}>{e.replace('_', ' ')}</span>
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--panel-2)]">
              <div className="h-full rounded-full" style={{ width: `${Math.round(scores[e] * 100)}%`, background: on ? 'var(--mode-frustrated)' : 'var(--muted)' }} />
            </div>
            <span className={clsx('w-9 text-right tabular-nums', on && 'font-semibold')}>{Math.round(scores[e] * 100)}%</span>
          </div>
        );
      })}
    </div>
  );
}
