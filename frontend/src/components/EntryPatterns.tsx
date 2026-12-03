import { createSignal, For, Show } from 'solid-js';
import { api, type EntryPattern } from '../lib/api';
import { PATTERNS } from '../lib/patterns';

/*
 * F6 (experimental): sentences that read like a common thinking pattern. Shown only above a
 * threshold tuned for precision on the training data's dev split, and phrased as a question,
 * because even experts often disagree on these. "Doesn't fit" is stored for later evaluation.
 */
export default function EntryPatterns(props: {
    entryId: number;
    body: string;
    found: EntryPattern[];
    dismissed: { pattern: string; start: number; end: number }[];
    highlight: (range: { start: number; end: number } | null) => void;
    changed: () => unknown;
}) {
    const [busy, setBusy] = createSignal(false);
    const isDismissed = (p: EntryPattern) =>
        props.dismissed.some((d) => d.pattern === p.pattern && d.start === p.start && d.end === p.end);
    const shown = () => props.found.filter((p) => !isDismissed(p));
    const hidden = () => props.found.filter(isDismissed);

    const set = async (p: { pattern: string; start: number; end: number }, dismissed: boolean) => {
        setBusy(true);
        try {
            await api.fixPattern(props.entryId, p.pattern, p.start, p.end, dismissed);
            props.highlight(null);
            await props.changed();
        } finally {
            setBusy(false);
        }
    };

    return (
        <Show when={props.found.length}>
            <section class="patterns">
                <h2 class="mood-title">Thinking patterns <span class="patterns-tag">experimental</span></h2>
                <p class="mood-note patterns-lede">
                    A sentence that might fit a common thinking pattern. Worth a second look, not a verdict.
                </p>
                <ul class="pattern-list">
                    <For each={shown()}>
                        {(p) => (
                            <li
                                class="pattern"
                                onMouseEnter={() => props.highlight({ start: p.start, end: p.end })}
                                onMouseLeave={() => props.highlight(null)}
                            >
                                <p class="pattern-quote">“{props.body.slice(p.start, p.end)}”</p>
                                <p class="pattern-name">
                                    {PATTERNS[p.pattern]?.name ?? p.pattern}?{' '}
                                    <span class="pattern-about">{PATTERNS[p.pattern]?.about}</span>
                                </p>
                                <button class="link-btn" disabled={busy()} onClick={() => set(p, true)}>
                                    Doesn’t fit
                                </button>
                            </li>
                        )}
                    </For>
                </ul>
                <Show when={hidden().length}>
                    <p class="mood-note">
                        Marked as not fitting:{' '}
                        <For each={hidden()}>
                            {(p, i) => (
                                <>
                                    {i() ? ', ' : ''}
                                    {PATTERNS[p.pattern]?.name ?? p.pattern} (
                                    <button class="link-btn" disabled={busy()} onClick={() => set(p, false)}>undo</button>)
                                </>
                            )}
                        </For>
                    </p>
                </Show>
            </section>
        </Show>
    );
}
