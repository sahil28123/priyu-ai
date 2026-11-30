import type { BehaviourMode } from '@/lib/types';

export const time = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
export const clock = (iso: string) => new Date(iso).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
export const ms = (n: number | null | undefined) => (n == null ? '—' : n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(1)} s`);
export const usd = (n: number | null | undefined) => (n == null ? 'n/a' : n < 0.01 ? `$${n.toFixed(5)}` : `$${n.toFixed(3)}`);
export const num = (n: number) => n.toLocaleString();

export const MODE_META: Record<BehaviourMode, { label: string; color: string; bg: string }> = {
  normal: { label: 'Normal', color: 'var(--mode-normal)', bg: 'var(--mode-normal-bg)' },
  concerned: { label: 'Concerned', color: 'var(--mode-concerned)', bg: 'var(--mode-concerned-bg)' },
  frustrated: { label: 'Frustrated', color: 'var(--mode-frustrated)', bg: 'var(--mode-frustrated-bg)' },
  angry: { label: 'Angry', color: 'var(--mode-angry)', bg: 'var(--mode-angry-bg)' },
  human_takeover: { label: 'Human takeover', color: 'var(--mode-takeover)', bg: 'var(--mode-takeover-bg)' },
};

export const TOOL_LABEL: Record<string, string> = {
  web_search: 'Searching the web',
  scrape_url: 'Reading a page',
  scrape_urls: 'Reading pages',
  crawl_site: 'Crawling a site',
  extract_structured: 'Extracting data',
  browser_open: 'Opening browser',
  browser_snapshot: 'Reading the page',
  browser_click: 'Clicking',
  browser_type: 'Typing',
  browser_screenshot: 'Taking a screenshot',
  browser_close: 'Closing browser',
  browser_task: 'Browser agent working',
};
