'use client';

import type { ChatMessage } from '@/lib/types';
import { Bot, Headset, LayoutDashboard, Loader2, Moon, SendHorizontal, Sun, WifiOff } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';
import { TOOL_LABEL } from '@/lib/format';
import type { AgentView } from '@/lib/useAgent';
import { MessageBubble } from './MessageBubble';

function dayLabel(iso: string): string {
  const d = new Date(iso);
  const today = new Date();
  const yesterday = new Date(Date.now() - 86_400_000);
  if (d.toDateString() === today.toDateString()) return 'Today';
  if (d.toDateString() === yesterday.toDateString()) return 'Yesterday';
  return d.toLocaleDateString([], { day: 'numeric', month: 'long', year: 'numeric' });
}

function subtitle(v: AgentView): string {
  if (v.connection !== 'open') return 'connecting…';
  if (v.state.human_takeover) return 'human takeover · autonomous replies paused';
  switch (v.status) {
    case 'analyzing':
    case 'planning':
      return 'thinking…';
    case 'generating':
      return 'typing…';
    case 'tool':
      return `${(v.active_tool && TOOL_LABEL[v.active_tool]) ?? 'Working'}…`;
    case 'error':
      return 'something went wrong';
    default:
      return 'online';
  }
}

export function ChatPanel({
  view,
  onSend,
  onLoadOlder,
  onToggleDashboard,
  theme,
  onToggleTheme,
}: {
  view: AgentView;
  onSend: (text: string) => void;
  onLoadOlder: () => void;
  onToggleDashboard: () => void;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
}) {
  const [draft, setDraft] = useState('');
  const scroller = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const stickToBottom = useRef(true);
  const prevHeight = useRef(0);

  const visible = view.messages;
  const last = visible.at(-1);
  const busy = ['analyzing', 'planning', 'generating', 'tool'].includes(view.status);
  const assistantStreaming = last?.role === 'assistant' && last.metadata.status === 'streaming';
  const showTyping = busy && !assistantStreaming && !view.state.human_takeover;

  // Keep pinned to the latest message unless the user scrolled up to read history.
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    if (prevHeight.current && el.scrollTop < 40 && !stickToBottom.current) {
      el.scrollTop = el.scrollHeight - prevHeight.current; // older messages were prepended
    } else if (stickToBottom.current) {
      el.scrollTop = el.scrollHeight;
    }
    prevHeight.current = el.scrollHeight;
  }, [visible, showTyping]);

  useEffect(() => {
    input.current?.focus();
  }, []);

  const onScroll = () => {
    const el = scroller.current!;
    stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    if (el.scrollTop < 60 && view.has_more && !view.loadingOlder) onLoadOlder();
  };

  const submit = () => {
    const text = draft.trim();
    if (!text) return;
    stickToBottom.current = true;
    onSend(text);
    setDraft('');
    requestAnimationFrame(() => {
      if (input.current) input.current.style.height = 'auto';
    });
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  let lastDay = '';
  let prev: ChatMessage | undefined;

  return (
    <section className="flex h-full min-w-0 flex-1 flex-col" aria-label="Chat">
      <header className="flex h-[60px] shrink-0 items-center gap-3 bg-[var(--header)] px-4 text-[var(--header-text)]">
        <div className="grid size-10 place-items-center rounded-full bg-white/15">
          <Bot className="size-5" aria-hidden />
        </div>
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-[16px] font-medium leading-tight">Adaptive Agent</h1>
          <p className="truncate text-[12.5px] opacity-80" aria-live="polite">
            {subtitle(view)}
          </p>
        </div>
        {view.connection !== 'open' && <WifiOff className="size-4 opacity-80" aria-label="Disconnected" />}
        <button onClick={onToggleTheme} className="rounded-full p-2 hover:bg-white/10" aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? <Sun className="size-5" /> : <Moon className="size-5" />}
        </button>
        <button onClick={onToggleDashboard} className="rounded-full p-2 hover:bg-white/10 xl:hidden" aria-label="Toggle intelligence panel">
          <LayoutDashboard className="size-5" />
        </button>
      </header>

      {view.state.human_takeover && (
        <div className="flex items-center gap-2 border-b border-[var(--border)] bg-[var(--mode-takeover-bg)] px-4 py-2 text-[13px] text-[var(--mode-takeover)]">
          <Headset className="size-4 shrink-0" aria-hidden />
          A human teammate has been asked to take over. Your messages are saved for them.
        </div>
      )}

      <div ref={scroller} onScroll={onScroll} className="chat-wallpaper scroll-thin flex-1 overflow-y-auto pb-3 pt-2">
        {view.loadingOlder && (
          <div className="flex justify-center py-2">
            <Loader2 className="size-4 animate-spin text-[var(--muted)]" />
          </div>
        )}
        {visible.length === 0 && (
          <div className="mx-auto mt-10 max-w-sm rounded-lg bg-[var(--bubble-system)] px-4 py-3 text-center text-[13px] text-[var(--muted)] shadow-sm">
            This is your one continuous conversation with the agent. It can research the live web, operate a real browser, and adapts how it talks to how you&apos;re feeling.
          </div>
        )}
        {visible.map((m) => {
          const day = dayLabel(m.created_at);
          const showDay = day !== lastDay;
          lastDay = day;
          const tail = !prev || prev.role !== m.role || showDay;
          prev = m;
          return (
            <div key={m.client_message_id ?? m.id}>
              {showDay && (
                <div className="my-2 flex justify-center">
                  <span className="rounded-md bg-[var(--panel)] px-2.5 py-1 text-[12px] text-[var(--muted)] shadow-sm">{day}</span>
                </div>
              )}
              <MessageBubble m={m} tail={tail} />
            </div>
          );
        })}
        {showTyping && (
          <div className="mt-2 flex px-3 sm:px-[6%]">
            <div className="bubble bubble-in tail rounded-lg rounded-tl-none bg-[var(--bubble-in)] px-3 py-2.5">
              <div className="typing flex gap-1" aria-label="Assistant is working">
                <span />
                <span />
                <span />
              </div>
            </div>
          </div>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className="flex shrink-0 items-end gap-2 bg-[var(--panel-2)] px-3 py-2.5"
      >
        <label htmlFor="composer" className="sr-only">
          Message
        </label>
        <textarea
          id="composer"
          ref={input}
          rows={1}
          value={draft}
          onChange={(e) => {
            setDraft(e.target.value);
            e.target.style.height = 'auto';
            e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
          }}
          onKeyDown={onKeyDown}
          placeholder="Type a message"
          className="scroll-thin max-h-40 min-h-[42px] flex-1 resize-none rounded-lg bg-[var(--panel)] px-3.5 py-2.5 text-[15px] leading-5 text-[var(--text)] outline-none placeholder:text-[var(--muted)] focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        />
        <button
          type="submit"
          disabled={!draft.trim()}
          className="grid size-[42px] shrink-0 place-items-center rounded-full bg-[var(--accent)] text-[var(--accent-text)] transition-opacity disabled:opacity-40"
          aria-label="Send message"
        >
          <SendHorizontal className="size-5" />
        </button>
      </form>
    </section>
  );
}
