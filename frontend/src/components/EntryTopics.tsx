import { createMemo, createSignal, For, Show } from 'solid-js';
import { api, type EntryTopic } from '../lib/api';
import { finalTopics, topicName, TOPICS } from '../lib/topics';

/*
 * What an entry is about (F8 topics): the model's topics plus the writer's corrections.
 * Pointing at a topic the model found highlights the sentences that made it think so.
 */
type Props = {
    entryId: number;
    found: EntryTopic[];
    overrides: Record<string, boolean>;
    highlight: (range: { start: number; end: number } | null) => void;
    changed: () => void;
};

export default function EntryTopics(props: Props) {
    const [busy, setBusy] = createSignal(false);
    const [error, setError] = createSignal('');
    const foundIds = createMemo(() => props.found.map((t) => t.topic));
    const shown = createMemo(() => finalTopics(foundIds(), props.overrides));
    const removed = createMemo(() => foundIds().filter((t) => props.overrides[t] === false));
    const addable = createMemo(() => TOPICS.filter((t) => !shown().includes(t)));
    const windowOf = (t: string) => props.found.find((f) => f.topic === t);

    const fix = async (topic: string, present: boolean | null) => {
        setBusy(true);
        setError('');
        props.highlight(null);
        try {
            await api.fixTopic(props.entryId, topic, present);
            props.changed();
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setBusy(false);
        }
    };

    return (
        <div class="topics">
            <span class="topics-label">About</span>
            <Show when={shown().length} fallback={<span class="topics-none">no topic found</span>}>
                <ul class="topic-chips">
                    <For each={shown()}>
                        {(t) => (
                            <li class="topic-chip">
                                <span
                                    class="topic-name"
                                    tabindex={windowOf(t) ? 0 : undefined}
                                    title={windowOf(t) ? 'Show the sentences behind this' : 'Added by you'}
                                    onMouseEnter={() => props.highlight(windowOf(t) ?? null)}
                                    onMouseLeave={() => props.highlight(null)}
                                    onFocus={() => props.highlight(windowOf(t) ?? null)}
                                    onBlur={() => props.highlight(null)}
                                >
                                    {topicName(t)}
                                </span>
                                <button
                                    class="topic-x"
                                    disabled={busy()}
                                    aria-label={`Not about ${topicName(t)}`}
                                    title={`Not about ${topicName(t)}`}
                                    onClick={() => fix(t, foundIds().includes(t) ? false : null)}
                                >
                                    ×
                                </button>
                            </li>
                        )}
                    </For>
                </ul>
            </Show>
            <Show when={addable().length}>
                <label>
                    <span class="visually-hidden">Add a topic</span>
                    <select
                        class="topic-add"
                        disabled={busy()}
                        onChange={(ev) => {
                            const t = ev.currentTarget.value;
                            ev.currentTarget.value = '';
                            if (t) void fix(t, props.overrides[t] === false ? null : true);
                        }}
                    >
                        <option value="">+ topic</option>
                        <For each={addable()}>{(t) => <option value={t}>{topicName(t)}</option>}</For>
                    </select>
                </label>
            </Show>
            <Show when={removed().length}>
                <span class="topics-removed">
                    Removed:{' '}
                    <For each={removed()}>
                        {(t, i) => (
                            <>
                                {i() > 0 ? ', ' : ''}
                                {topicName(t)}{' '}
                                <button class="link-btn" disabled={busy()} onClick={() => fix(t, null)}>undo</button>
                            </>
                        )}
                    </For>
                </span>
            </Show>
            <Show when={error()}>
                <p class="notice" role="alert">{error()}</p>
            </Show>
        </div>
    );
}
