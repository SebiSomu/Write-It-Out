import { useLocation, useNavigate, useParams } from '@solidjs/router';
import { createSignal, onCleanup, onMount, Show } from 'solid-js';
import { api, ApiError } from '../lib/api';
import { countWords, longDate, plural, time } from '../lib/dates';
import { setWriting } from '../components/Shell';
import { beforeLogout, username } from '../lib/vault';

type SaveState = 'idle' | 'saving' | 'saved' | 'error';
const SAVE_DELAY = 800;

/** One greeting per visit: a time-of-day line plus a few plain ones. The name is filled in reactively. */
const GREETINGS: ((name: string, part: string) => string)[] = [
    (n, part) => `${part}, ${n}.`,
    (n) => `Hello, ${n}. What's on your mind?`,
    (n) => `Welcome back, ${n}.`,
    (n) => `Hi ${n}, take your time.`,
    (n) => `Hello, ${n}. Write it out.`,
];
const dayPart = () => {
    const h = new Date().getHours();
    return h < 5 ? 'Still up' : h < 12 ? 'Good morning' : h < 18 ? 'Good afternoon' : 'Good evening';
};

export default function Write() {
    const params = useParams();
    const navigate = useNavigate();
    const pick = Math.floor(Math.random() * GREETINGS.length);
    const part = dayPart();
    const greeting = () => GREETINGS[pick](username() ?? 'there', part);
    const editingId = () => (params.id ? Number(params.id) : null);
    // A prompt handed over from the weekly reflection, shown above the page until dismissed.
    const location = useLocation<{ prompt?: string }>();
    const [prompt, setPrompt] = createSignal(location.state?.prompt ?? '');

    const [id, setId] = createSignal<number | null>(null);
    const [title, setTitle] = createSignal('');
    const [body, setBody] = createSignal('');
    const [startedAt, setStartedAt] = createSignal(new Date());
    const [state, setState] = createSignal<SaveState>('idle');
    const [savedAt, setSavedAt] = createSignal<Date | null>(null);
    const [error, setError] = createSignal('');
    const [loading, setLoading] = createSignal(true);

    let textarea!: HTMLTextAreaElement;
    let titleInput!: HTMLInputElement;
    let timer: number | undefined;
    let inflight: Promise<void> = Promise.resolve();
    let dirty = false;

    const fit = () => {
        textarea.style.height = 'auto';
        textarea.style.height = `${textarea.scrollHeight}px`;
    };

    onMount(async () => {
        try {
            // Editing an existing entry, or resuming the latest unfinished one.
            const target = editingId() ?? (await api.list('draft'))[0]?.id ?? null;
            if (target !== null) {
                const e = await api.get(target);
                setId(e.id);
                setTitle(e.title);
                setBody(e.body);
                setStartedAt(new Date(e.created_at));
                setSavedAt(new Date(e.updated_at));
                setState('saved');
            }
        } catch (e) {
            setError(e instanceof ApiError ? e.message : String(e));
        } finally {
            setLoading(false);
            queueMicrotask(() => {
                fit();
                // A new note starts in the title; a note you're returning to starts at the end of the text.
                if (id() === null) {
                    titleInput.focus();
                } else {
                    textarea.focus();
                    textarea.setSelectionRange(textarea.value.length, textarea.value.length);
                }
            });
        }
    });

    const save = () => {
        if (!dirty) return inflight;
        dirty = false;
        const text = body();
        const head = title();
        setState('saving');
        inflight = inflight.then(async () => {
            try {
                const current = id();
                if (current === null) {
                    if (!text.trim() && !head.trim()) { setState('idle'); return; }
                    const e = await api.create(head, text);
                    setId(e.id);
                    setStartedAt(new Date(e.created_at));
                } else {
                    await api.update(current, { title: head, body: text });
                }
                setSavedAt(new Date());
                setState('saved');
                setError('');
            } catch (e) {
                dirty = true;
                setState('error');
                setError(e instanceof ApiError ? e.message : String(e));
            }
        });
        return inflight;
    };

    const touch = () => {
        dirty = true;
        setWriting(true);
        window.clearTimeout(timer);
        timer = window.setTimeout(save, SAVE_DELAY);
    };
    const onBody = (value: string) => { setBody(value); fit(); touch(); };
    const onTitle = (value: string) => { setTitle(value); touch(); };
    const hasContent = () => !!(body().trim() || title().trim());

    const finish = async () => {
        if (!hasContent()) return;
        window.clearTimeout(timer);
        dirty = true;
        await save();
        const current = id();
        if (current === null || state() === 'error') return;
        try {
            await api.update(current, { status: 'done' });
            setWriting(false);
            navigate(`/entries/${current}/feel`);
        } catch (e) {
            setError(e instanceof ApiError ? e.message : String(e));
        }
    };

    const onKeyDown = (e: KeyboardEvent) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            finish();
        }
    };

    const flush = () => { if (dirty) save(); };
    const unregister = beforeLogout(() => { window.clearTimeout(timer); return save(); });
    window.addEventListener('beforeunload', flush);
    onCleanup(() => {
        unregister();
        window.clearTimeout(timer);
        window.removeEventListener('beforeunload', flush);
        flush();
        setWriting(false);
    });

    const status = () => {
        switch (state()) {
            case 'saving': return 'Saving…';
            case 'saved': return savedAt() ? `Saved at ${time(savedAt()!)}` : 'Saved';
            case 'error': return 'Not saved';
            default: return 'Saved as you write';
        }
    };

    return (
        <>
            <div class="greeting-wrap"><p class="greeting">{greeting()}</p></div>
            <p class="note-date">{longDate(startedAt())}</p>
            <Show when={prompt()}>
                <div class="write-prompt">
                    <p>{prompt()}</p>
                    <button class="link-btn" onClick={() => setPrompt('')}>Hide prompt</button>
                </div>
            </Show>
            <label for="note-title" class="skip">Title</label>
            <input
                id="note-title"
                ref={titleInput}
                class="note-title"
                value={title()}
                onInput={(e) => onTitle(e.currentTarget.value)}
                onKeyDown={(e) => {
                    if (e.key === 'Enter') { e.preventDefault(); textarea.focus(); } else onKeyDown(e);
                }}
                placeholder="Title"
                maxLength={120}
                autocomplete="off"
                disabled={loading()}
            />
            <label for="page" class="skip">Entry</label>
            <textarea
                id="page"
                ref={textarea}
                class="page"
                value={body()}
                onInput={(e) => onBody(e.currentTarget.value)}
                onKeyDown={onKeyDown}
                placeholder={loading() ? '' : 'Start writing…'}
                disabled={loading()}
                spellcheck
            />
            <div class="writebar">
                <span>{plural(countWords(`${title()} ${body()}`), 'word')}</span>
                <span class={state() === 'error' ? 'status-error' : 'status-saved'} role="status" aria-live="polite">
                    {status()}
                </span>
                <span class="spacer" />
                <Show when={error()}>
                    <span class="notice">{error()}</span>
                </Show>
                <span class="hint">Ctrl + Enter</span>
                <button class="btn btn-primary" onClick={finish} disabled={!hasContent() || loading()}>
                    Done
                </button>
            </div>
        </>
    );
}
