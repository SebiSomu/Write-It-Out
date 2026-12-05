import { A } from '@solidjs/router';
import { createResource, createSignal, For, Show } from 'solid-js';
import { api, ApiError, type TopicEvaluation } from '../lib/api';
import { longDate } from '../lib/dates';
import { topicName, TopicTitle } from '../lib/topics';

/**
 * F8 check: label your own entries with the 11 topics, without seeing what the model found, then
 * see how the model's topics compare. Labels stay in the encrypted journal.
 */
export default function TopicLabels() {
    const [state, { refetch: reloadState }] = createResource(api.topicLabels);
    const [pos, setPos] = createSignal(0); // index into the queue; "Skip" moves it on
    const current = () => state()?.queue[pos()];
    const [entry] = createResource(current, (id) => api.get(id));
    const [picked, setPicked] = createSignal<Set<string>>(new Set());
    const [saving, setSaving] = createSignal(false);
    const [error, setError] = createSignal('');

    const toggle = (t: string) => {
        const next = new Set(picked());
        if (next.has(t)) next.delete(t);
        else next.add(t);
        setPicked(next);
    };

    const save = async () => {
        const id = current();
        if (id === undefined) return;
        setSaving(true);
        setError('');
        try {
            await api.setTopicLabel(id, [...picked()]);
            setPicked(new Set<string>());
            await reloadState();
            setPos((p) => Math.min(p, Math.max(0, (state()?.queue.length ?? 1) - 1)));
            void reloadEval();
        } catch (e) {
            setError(e instanceof ApiError ? e.message : String(e));
        } finally {
            setSaving(false);
        }
    };
    const skip = () => {
        setPicked(new Set<string>());
        setPos((p) => p + 1);
    };

    // Results: labelled entries without a topics analysis yet are read one at a time first.
    const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);
    const [evaluation, { refetch: reloadEval }] = createResource(async (): Promise<TopicEvaluation> => {
        let ev = await api.topicEvaluation();
        if (ev.available && ev.missing.length) {
            setProgress({ done: 0, total: ev.missing.length });
            for (const [k, id] of ev.missing.entries()) {
                await api.analysis(id, ['topics']).catch(() => null);
                setProgress({ done: k + 1, total: ev.missing.length });
            }
            setProgress(null);
            ev = await api.topicEvaluation();
        }
        return ev;
    });
    const pct = (x: number) => `${Math.round(x * 100)}%`;

    return (
        <>
            <h1 class="page-title">Check the topic model</h1>
            <p class="lede">
                The topic model was tested on short answers from another study, not on journal entries. Tick the topics each
                of your entries is about, and you’ll see how well its topics match yours. You won’t see what the model found
                while you label, so it can’t sway you.
            </p>

            <Show when={state.error}>
                <p class="notice">{state.error?.message}</p>
            </Show>
            <Show when={state()}>
                {(s) => (
                    <p class="tl-progress">
                        {s().labelled} of {s().total} entries labelled
                        <Show when={s().stale.length}>
                            {' '}({s().stale.length} changed since you labelled {s().stale.length === 1 ? 'it' : 'them'}, so{' '}
                            {s().stale.length === 1 ? 'it is' : 'they are'} back in the list)
                        </Show>
                        . About 30 gives a first impression; more makes the numbers steadier.
                    </p>
                )}
            </Show>

            <Show
                when={current() !== undefined}
                fallback={
                    <Show when={state() && state()!.total > 0}>
                        <p class="mood-note">
                            {state()!.queue.length ? 'You skipped the rest. ' : 'Every entry is labelled. '}
                            <Show when={state()!.queue.length}>
                                <button class="link-btn" onClick={() => setPos(0)}>Go back to the skipped ones</button>
                            </Show>
                        </p>
                    </Show>
                }
            >
                <section class="tl-card" aria-label="Entry to label">
                    <Show when={entry()} fallback={<p class="mood-note">Loading the entry…</p>}>
                        {(e) => (
                            <>
                                <p class="note-date">{longDate(new Date(e().created_at))}</p>
                                <h2 class="tl-title">{e().title || 'Untitled'}</h2>
                                <div class="reading tl-body">{e().body}</div>
                            </>
                        )}
                    </Show>
                    <fieldset class="tl-topics">
                        <legend class="feeling-group-label">What is this entry about? Tick every topic that fits.</legend>
                        <div class="feeling-words">
                            <For each={state()?.topics ?? []}>
                                {(t) => (
                                    <button
                                        type="button"
                                        class="feeling-word"
                                        aria-pressed={picked().has(t)}
                                        onClick={() => toggle(t)}
                                    >
                                        {topicName(t)}
                                    </button>
                                )}
                            </For>
                        </div>
                    </fieldset>
                    <div class="actions">
                        <Show when={error()}>
                            <p class="notice">{error()}</p>
                        </Show>
                        <button class="btn" onClick={skip} disabled={saving()}>
                            Skip for now
                        </button>
                        <button class="btn btn-primary" onClick={save} disabled={saving() || !entry()}>
                            {picked().size ? 'Save and next' : 'None of these, next'}
                        </button>
                    </div>
                </section>
            </Show>

            <section class="tl-results" aria-labelledby="tl-results-title">
                <h2 id="tl-results-title" class="section-title">How the model compares</h2>
                <Show when={progress()}>
                    {(p) => (
                        <p class="mood-note mood-pending">
                            Reading topics for labelled entries… {p().done} of {p().total}
                        </p>
                    )}
                </Show>
                <Show when={evaluation()}>
                    {(ev) => (
                        <Show
                            when={ev().available ? (ev() as Extract<TopicEvaluation, { available: true }>) : undefined}
                            fallback={<p class="mood-note">{(ev() as { reason: string }).reason}</p>}
                        >
                            {(r) => (
                                <Show when={r().metrics} fallback={<p class="mood-note">Label a few entries to see results.</p>}>
                                    {(m) => (
                                        <>
                                            <p>
                                                On your {m().n} labelled {m().n === 1 ? 'entry' : 'entries'}, the model’s topics
                                                score <strong>macro-F1 {m().macro_f1?.toFixed(2) ?? '–'}</strong>
                                                <Show when={m().macro_f1_ci}>
                                                    {(ci) => <> (95% interval {ci()[0].toFixed(2)}–{ci()[1].toFixed(2)})</>}
                                                </Show>
                                                , over the {m().macro_over} topics that occur in your labels. Micro-F1{' '}
                                                {m().micro_f1.toFixed(2)}; exactly the same topics as yours in {pct(m().exact_match)} of
                                                entries.
                                                <Show when={r().reference}>
                                                    {(ref) => (
                                                        <> For comparison, it scored {ref().macro_f1.toFixed(2)} on {ref().on}.</>
                                                    )}
                                                </Show>
                                            </p>
                                            <Show when={m().n < 10}>
                                                <p class="mood-note">With fewer than 10 entries there is no interval yet; the numbers move a lot.</p>
                                            </Show>
                                            <table class="pm-table tl-table">
                                                <thead>
                                                    <tr>
                                                        <th>Topic</th>
                                                        <th>You</th>
                                                        <th>Model</th>
                                                        <th>Precision</th>
                                                        <th>Recall</th>
                                                        <th>F1</th>
                                                    </tr>
                                                </thead>
                                                <tbody>
                                                    <For each={Object.entries(m().per_topic).filter(([, s]) => s.support || s.predicted)}>
                                                        {([t, s]) => (
                                                            <tr classList={{ 'tl-few': m().too_few.includes(t) }}>
                                                                <td>{TopicTitle(t)}</td>
                                                                <td>{s.support}</td>
                                                                <td>{s.predicted}</td>
                                                                <td>{s.predicted ? pct(s.precision) : '–'}</td>
                                                                <td>{s.support ? pct(s.recall) : '–'}</td>
                                                                <td>{s.support ? s.f1.toFixed(2) : '–'}</td>
                                                            </tr>
                                                        )}
                                                    </For>
                                                </tbody>
                                            </table>
                                            <p class="mood-note">
                                                You / Model: how many entries have the topic. Precision: of the model’s, how many
                                                you agreed with. Recall: of yours, how many it found.
                                                <Show when={m().too_few.length}>
                                                    {' '}Greyed rows have fewer than {m().min_support} of your entries, too few to judge.
                                                </Show>{' '}
                                                Your topic corrections on entry pages don’t count here: this scores the model alone
                                                ({r().model}).
                                            </p>
                                            <Show when={r().disagreements.length}>
                                                <details class="loop-how">
                                                    <summary>Where you and the model differ ({r().disagreements.length})</summary>
                                                    <ul class="tl-diffs">
                                                        <For each={r().disagreements}>
                                                            {(d) => (
                                                                <li>
                                                                    <A href={`/entries/${d.id}`}>{d.title || 'Untitled'}</A>: you{' '}
                                                                    {d.yours.map(topicName).join(', ') || 'none'}; model{' '}
                                                                    {d.model.map(topicName).join(', ') || 'none'}
                                                                </li>
                                                            )}
                                                        </For>
                                                    </ul>
                                                </details>
                                            </Show>
                                        </>
                                    )}
                                </Show>
                            )}
                        </Show>
                    )}
                </Show>
            </section>
        </>
    );
}
