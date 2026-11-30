'use client';

import { BEHAVIOUR_MODES, type BehaviourMode, type EmotionResult, type FrustrationAnalysis, type SentimentResult } from '@/lib/types';
import { FlaskConical, History, Loader2 } from 'lucide-react';
import { useState } from 'react';
import { post } from '@/lib/api';
import { MODE_META, ms } from '@/lib/format';
import { Bar, Card, EmotionBars, ModeBadge } from './ui';

interface LabResult {
  classifier: SentimentResult;
  emotions: EmotionResult;
  analysis: FrustrationAnalysis;
  behaviour: { mode: BehaviourMode; changed: boolean; reason: string };
}

interface ReplayStep {
  message_id: string;
  text: string;
  sentiment: string;
  emotions?: string[];
  message_frustration: number;
  frustration: number;
  mode: BehaviourMode;
  changed: boolean;
  reason: string;
}

const SAMPLES = [
  'Find me three hotels in Bali under ₹5,000 per night',
  'This is still not working and I already told you my dates',
  'yaar kitni baar bolu, abhi tak nahi chal raha',
  'यह बिल्कुल बेकार है, कितनी बार बताना पड़ेगा?',
  'Oh great, just great. Thanks for nothing.',
  'kisi insaan se baat karao please',
  'thanks, that worked perfectly!',
];

export function Lab() {
  const [text, setText] = useState(SAMPLES[2]);
  const [prior, setPrior] = useState(0);
  const [mode, setMode] = useState<BehaviourMode>('normal');
  const [result, setResult] = useState<LabResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [replay, setReplay] = useState<ReplayStep[] | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await post<LabResult>('/api/lab/sentiment', { text, prior: { frustration: prior, urgency: 0, mode, history: [] } }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const runReplay = async () => {
    setReplaying(true);
    setError(null);
    try {
      setReplay((await post<{ steps: ReplayStep[] }>('/api/lab/replay')).steps);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setReplaying(false);
    }
  };

  return (
    <div className="space-y-3">
      <Card title="Sentiment testing lab">
        <p className="mb-2 text-[12px] text-[var(--muted)]">Runs the local model, frustration engine and behaviour controller without touching the conversation.</p>
        <label htmlFor="lab-text" className="sr-only">Test message</label>
        <textarea
          id="lab-text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={3}
          className="w-full resize-y rounded-md border border-[var(--border)] bg-[var(--panel-2)] p-2 text-[13px] outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        />
        <div className="mt-1 flex flex-wrap gap-1">
          {SAMPLES.map((s) => (
            <button key={s} onClick={() => setText(s)} className="max-w-full truncate rounded-full border border-[var(--border)] px-2 py-0.5 text-[11px] text-[var(--muted)] hover:text-[var(--text)]">
              {s.length > 32 ? `${s.slice(0, 32)}…` : s}
            </button>
          ))}
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2 text-[12px]">
          <label className="flex flex-col gap-1">
            <span className="text-[var(--muted)]">Prior frustration: {prior}</span>
            <input type="range" min={0} max={100} value={prior} onChange={(e) => setPrior(Number(e.target.value))} className="accent-[var(--accent)]" />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[var(--muted)]">Prior mode</span>
            <select value={mode} onChange={(e) => setMode(e.target.value as BehaviourMode)} className="rounded-md border border-[var(--border)] bg-[var(--panel-2)] px-1.5 py-1">
              {BEHAVIOUR_MODES.map((m) => (
                <option key={m} value={m}>
                  {MODE_META[m].label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button
          onClick={run}
          disabled={busy || !text.trim()}
          className="mt-2 inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-text)] disabled:opacity-60"
        >
          {busy ? <Loader2 className="size-3.5 animate-spin" /> : <FlaskConical className="size-3.5" />} Analyse
        </button>
        {error && <p className="mt-2 text-[12px] text-[var(--err)]">{error}</p>}

        {result && (
          <div className="mt-3 space-y-2 rounded-lg bg-[var(--panel-2)] p-2.5 text-[12px]">
            <div className="flex items-center justify-between">
              <span>
                <b className="capitalize">{result.classifier.label}</b> · {(result.classifier.confidence * 100).toFixed(0)}%
              </span>
              <span className="text-[var(--muted)]">
                {result.classifier.source} · {ms(result.classifier.latencyMs)}
              </span>
            </div>
            <div className="space-y-1">
              <Bar label="negative" value={result.classifier.scores.negative} color="var(--mode-angry)" />
              <Bar label="neutral" value={result.classifier.scores.neutral} color="var(--muted)" />
              <Bar label="positive" value={result.classifier.scores.positive} color="var(--mode-normal)" />
            </div>
            <div className="flex items-baseline justify-between">
              <span className="font-medium">Emotion signals</span>
              <span className="text-[var(--muted)]">{result.emotions.source} · {ms(result.emotions.latencyMs)}</span>
            </div>
            <EmotionBars scores={result.emotions.scores} detected={result.emotions.detected} />
            <div className="grid grid-cols-3 gap-2 tabular-nums">
              <div>
                <div className="text-[var(--muted)]">Message</div>
                <b>{result.analysis.message_frustration}</b>
              </div>
              <div>
                <div className="text-[var(--muted)]">Smoothed</div>
                <b>{result.analysis.frustration_score}</b>
              </div>
              <div>
                <div className="text-[var(--muted)]">Urgency</div>
                <b>{result.analysis.urgency_score}</b>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <ModeBadge mode={result.behaviour.mode} />
              <span className="text-[var(--muted)]">{result.behaviour.reason}</span>
            </div>
            {result.analysis.signals.length > 0 && (
              <ul className="list-disc pl-4 text-[var(--muted)]">
                {result.analysis.signals.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </Card>

      <Card
        title="Conversation replay"
        action={
          <button onClick={runReplay} disabled={replaying} className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] px-2 py-0.5 text-[12px] disabled:opacity-60">
            {replaying ? <Loader2 className="size-3 animate-spin" /> : <History className="size-3" />} Replay
          </button>
        }
      >
        <p className="text-[12px] text-[var(--muted)]">Re-runs every stored user message through the current thresholds and model, from a clean state. No LLM calls, no writes.</p>
        {replay && (
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-[11.5px] tabular-nums">
              <thead className="text-[var(--muted)]">
                <tr>
                  <th className="py-1 font-normal">Message</th>
                  <th className="font-normal">Sent.</th>
                  <th className="font-normal">Emotions</th>
                  <th className="font-normal">Msg</th>
                  <th className="font-normal">Score</th>
                  <th className="font-normal">Mode</th>
                </tr>
              </thead>
              <tbody>
                {replay.map((s) => (
                  <tr key={s.message_id} className="border-t border-[var(--border)]" title={s.reason}>
                    <td className="max-w-[140px] truncate py-1 pr-2">{s.text}</td>
                    <td>{s.sentiment.slice(0, 3)}</td>
                    <td className="max-w-[90px] truncate text-[var(--muted)]">{s.emotions?.join(', ') || '—'}</td>
                    <td>{s.message_frustration}</td>
                    <td>{s.frustration}</td>
                    <td>
                      <span style={{ color: MODE_META[s.mode].color, fontWeight: s.changed ? 600 : 400 }}>{MODE_META[s.mode].label}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {replay.length === 0 && <p className="py-2 text-[12px] text-[var(--muted)]">No user messages to replay.</p>}
          </div>
        )}
      </Card>
    </div>
  );
}
