'use client';

import clsx from 'clsx';
import { X } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { AgentView } from '@/lib/useAgent';
import { Timeline, Tools } from './Activity';
import { Lab } from './Lab';
import { Overview } from './Overview';
import { Settings } from './Settings';

const TABS = ['Overview', 'Timeline', 'Tools', 'Lab', 'Settings'] as const;
type Tab = (typeof TABS)[number];

export function IntelligencePanel({ view, open, onClose }: { view: AgentView; open: boolean; onClose: () => void }) {
  const [tab, setTab] = useState<Tab>('Overview');

  useEffect(() => {
    try {
      const saved = localStorage.getItem('panel-tab') as Tab | null;
      if (saved && TABS.includes(saved)) setTab(saved);
    } catch {}
  }, []);
  const select = (t: Tab) => {
    setTab(t);
    try {
      localStorage.setItem('panel-tab', t);
    } catch {}
  };

  const running = view.tools.filter((t) => t.status === 'running').length;

  return (
    <aside
      aria-label="Agent intelligence panel"
      className={clsx(
        'flex h-full w-full flex-col border-l border-[var(--border)] bg-[var(--panel-2)] sm:w-[440px]',
        'fixed inset-y-0 right-0 z-30 transition-transform xl:static xl:translate-x-0',
        open ? 'translate-x-0 shadow-2xl xl:shadow-none' : 'translate-x-full',
      )}
    >
      <div className="flex h-[60px] shrink-0 items-center justify-between border-b border-[var(--border)] px-3">
        <div>
          <h2 className="text-[14px] font-semibold">Agent intelligence</h2>
          <p className="text-[11.5px] text-[var(--muted)]">Live runtime events · developer view</p>
        </div>
        <button onClick={onClose} className="rounded-full p-2 hover:bg-[var(--panel)] xl:hidden" aria-label="Close panel">
          <X className="size-4" />
        </button>
      </div>
      <nav className="flex shrink-0 gap-1 overflow-x-auto border-b border-[var(--border)] px-2 py-1.5" role="tablist">
        {TABS.map((t) => (
          <button
            key={t}
            role="tab"
            aria-selected={tab === t}
            onClick={() => select(t)}
            className={clsx(
              'relative rounded-md px-2.5 py-1 text-[12.5px] font-medium',
              tab === t ? 'bg-[var(--panel)] text-[var(--text)] shadow-sm' : 'text-[var(--muted)] hover:text-[var(--text)]',
            )}
          >
            {t}
            {t === 'Tools' && running > 0 && <span className="ml-1 inline-block size-1.5 animate-pulse rounded-full bg-[var(--accent)]" aria-label={`${running} running`} />}
          </button>
        ))}
      </nav>
      <div className="scroll-thin flex-1 overflow-y-auto p-3">
        {tab === 'Overview' && <Overview view={view} />}
        {tab === 'Timeline' && <Timeline view={view} />}
        {tab === 'Tools' && <Tools view={view} />}
        {tab === 'Lab' && <Lab />}
        {tab === 'Settings' && <Settings view={view} />}
      </div>
    </aside>
  );
}
