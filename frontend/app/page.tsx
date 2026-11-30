'use client';

import { Loader2, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';
import { ChatPanel } from '@/components/chat/ChatPanel';
import { IntelligencePanel } from '@/components/dashboard/IntelligencePanel';
import { API_URL } from '@/lib/api';
import { useAgent } from '@/lib/useAgent';

export default function Home() {
  const { view, send, loadOlder, reload } = useAgent();
  const [panelOpen, setPanelOpen] = useState(false);
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setTheme((document.documentElement.dataset.theme as 'light' | 'dark') ?? 'light');
  }, []);

  useEffect(() => {
    if (view) return setFailed(false);
    const t = setTimeout(() => setFailed(true), 4_000);
    return () => clearTimeout(t);
  }, [view]);

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem('theme', next);
    } catch {}
  };

  if (!view) {
    return (
      <main className="grid h-dvh place-items-center bg-[var(--bg)] p-4 text-center">
        {failed ? (
          <div className="max-w-sm space-y-2 text-[14px]">
            <p className="font-medium">Can&apos;t reach the agent server.</p>
            <p className="text-[var(--muted)]">
              Expected it at <code>{API_URL}</code>. Start it with <code>npm run dev</code> and check the server log.
            </p>
            <button onClick={() => void reload().catch(() => undefined)} className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-[13px] text-[var(--accent-text)]">
              <RefreshCw className="size-3.5" /> Retry
            </button>
          </div>
        ) : (
          <Loader2 className="size-6 animate-spin text-[var(--muted)]" aria-label="Loading" />
        )}
      </main>
    );
  }

  return (
    <main className="flex h-dvh overflow-hidden bg-[var(--bg)]">
      <ChatPanel
        view={view}
        onSend={(t) => void send(t)}
        onLoadOlder={() => void loadOlder().catch(() => undefined)}
        onToggleDashboard={() => setPanelOpen((o) => !o)}
        theme={theme}
        onToggleTheme={toggleTheme}
      />
      {panelOpen && <div className="fixed inset-0 z-20 bg-black/30 xl:hidden" onClick={() => setPanelOpen(false)} aria-hidden />}
      <IntelligencePanel view={view} open={panelOpen} onClose={() => setPanelOpen(false)} />
    </main>
  );
}
