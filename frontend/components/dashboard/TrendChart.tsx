'use client';

import type { BehaviourThresholds, SentimentEventRecord } from '@/lib/types';
import { useRef, useState } from 'react';
import { clock } from '@/lib/format';

const W = 360;
const H = 140;
const PAD = { top: 8, right: 78, bottom: 16, left: 26 };

/**
 * Conversation frustration over user messages, with behaviour-mode thresholds as
 * labelled hairlines. Single series: the title names it, so no legend.
 */
export function TrendChart({ events, thresholds }: { events: SentimentEventRecord[]; thresholds: BehaviourThresholds }) {
  const data = events.slice(-30);
  const [hover, setHover] = useState<number | null>(null);
  const svg = useRef<SVGSVGElement>(null);

  if (data.length === 0) {
    return <p className="py-6 text-center text-[12px] text-[var(--muted)]">No messages analysed yet.</p>;
  }

  const iw = W - PAD.left - PAD.right;
  const ih = H - PAD.top - PAD.bottom;
  const x = (i: number) => PAD.left + (data.length === 1 ? iw / 2 : (i / (data.length - 1)) * iw);
  const y = (v: number) => PAD.top + ih - (v / 100) * ih;
  const path = data.map((e, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(e.frustration_score).toFixed(1)}`).join('');
  const lines = [
    { v: thresholds.concerned, label: 'concerned' },
    { v: thresholds.frustrated, label: 'frustrated' },
    { v: thresholds.angry, label: 'angry' },
    { v: thresholds.takeover, label: 'takeover' },
  ];

  const onMove = (clientX: number) => {
    const rect = svg.current!.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    let best = 0;
    data.forEach((_, i) => {
      if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
    });
    setHover(best);
  };

  const h = hover !== null ? data[hover] : null;
  const last = data.at(-1)!;

  return (
    <div className="relative">
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="img"
        aria-label={`Frustration over the last ${data.length} messages, currently ${Math.round(last.frustration_score)}`}
        onPointerMove={(e) => onMove(e.clientX)}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 100].map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={PAD.left + iw} y1={y(v)} y2={y(v)} stroke="var(--border)" strokeWidth={1} />
            <text x={PAD.left - 6} y={y(v) + 3.5} textAnchor="end" fontSize={10} fill="var(--muted)">
              {v}
            </text>
          </g>
        ))}
        {lines.map((l) => (
          <g key={l.label}>
            <line x1={PAD.left} x2={PAD.left + iw} y1={y(l.v)} y2={y(l.v)} stroke="var(--border)" strokeWidth={1} />
            <text x={PAD.left + iw + 6} y={y(l.v) + 3.5} fontSize={10} fill="var(--muted)">
              {l.label} {l.v}
            </text>
          </g>
        ))}
        <path d={path} fill="none" stroke="var(--accent)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        {hover !== null && (
          <line x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={PAD.top + ih} stroke="var(--muted)" strokeWidth={1} opacity={0.6} />
        )}
        {data.map((e, i) =>
          i === data.length - 1 || i === hover ? (
            <circle key={e.id} cx={x(i)} cy={y(e.frustration_score)} r={4} fill="var(--accent)" stroke="var(--panel)" strokeWidth={2} />
          ) : null,
        )}
      </svg>
      {h && hover !== null && (
        <div
          className="pointer-events-none absolute top-0 z-10 w-44 -translate-x-1/2 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-2 text-[11.5px] shadow-lg"
          style={{ left: `${Math.min(80, Math.max(20, (x(hover) / W) * 100))}%` }}
        >
          <div className="text-[15px] font-semibold tabular-nums">{Math.round(h.frustration_score)}</div>
          <div className="text-[var(--muted)]">frustration · {clock(h.created_at)}</div>
          <div className="mt-1">
            {h.sentiment} ({(h.confidence * 100).toFixed(0)}%) · urgency {Math.round(h.urgency_score)}
          </div>
          {h.details?.recommended_mode && <div className="text-[var(--muted)]">suggests {h.details.recommended_mode.replace('_', ' ')}</div>}
        </div>
      )}
      <details className="mt-1 text-[12px]">
        <summary className="cursor-pointer select-none text-[var(--muted)]">Table view</summary>
        <table className="mt-1 w-full text-left tabular-nums">
          <thead className="text-[var(--muted)]">
            <tr>
              <th className="font-normal">Time</th>
              <th className="font-normal">Sentiment</th>
              <th className="font-normal">Message</th>
              <th className="font-normal">Frustration</th>
              <th className="font-normal">Urgency</th>
            </tr>
          </thead>
          <tbody>
            {data
              .slice()
              .reverse()
              .map((e) => (
                <tr key={e.id} className="border-t border-[var(--border)]">
                  <td>{clock(e.created_at)}</td>
                  <td>{e.sentiment}</td>
                  <td>{e.details?.message_frustration ?? '—'}</td>
                  <td>{Math.round(e.frustration_score)}</td>
                  <td>{Math.round(e.urgency_score)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
