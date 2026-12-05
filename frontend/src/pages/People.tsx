import { A } from '@solidjs/router';
import { createEffect, createResource, createSignal, For, Match, onCleanup, Show, Switch } from 'solid-js';
import { api, type PersonMood, type TopicGroup } from '../lib/api';
import { topicName, TopicTitle } from '../lib/topics';
import { plural } from '../lib/dates';

/*
 * F8 people: names found in finished entries, the writer's corrections (merge, not a person),
 * and whether entries mentioning someone read differently. The comparison only appears with
 * enough entries on both sides and after correcting for testing many people (see app/people.py).
 */

const dayMonth = (iso: string) => new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'long' });
const fmt = (x: number) => (x > 0 ? '+' : '') + x.toFixed(2);

function MoodLine(props: { name: string; mood: PersonMood | null; minN: number; them?: string }) {
    const m = () => props.mood;
    const them = () => props.them ?? 'them';
    return (
        <Show when={m()}>
            {(mood) => (
                <Switch>
                    <Match when={!mood().tested}>
                        <p class="person-mood is-quiet">
                            {mood().n_with < props.minN
                                ? `Comparing needs at least ${props.minN} read entries ${props.them ? 'about it' : 'mentioning them'}; there ${mood().n_with === 1 ? 'is' : 'are'} ${mood().n_with}.`
                                : `Comparing needs at least ${props.minN} read entries without ${them()}; there ${mood().n_without === 1 ? 'is' : 'are'} ${mood().n_without}.`}
                        </p>
                    </Match>
                    <Match when={mood().clear}>
                        <p class="person-mood">
                            Entries {props.them ? 'about' : 'mentioning'} {props.name} read{' '}
                            <strong>{mood().diff! > 0 ? 'more pleasant' : 'less pleasant'}</strong> than your other entries.
                            <span class="person-stats">
                                Difference {fmt(mood().diff!)} on the 1–5 scale (95% interval {fmt(mood().ci![0])} to{' '}
                                {fmt(mood().ci![1])}), {plural(mood().n_with, 'entry')} with, {mood().n_without} without.
                            </span>
                        </p>
                    </Match>
                    <Match when={mood().tested}>
                        <p class="person-mood is-quiet">
                            No clear difference from your other entries ({mood().n_with} with, {mood().n_without} without).
                        </p>
                    </Match>
                </Switch>
            )}
        </Show>
    );
}

export default function People() {
    const [data, { refetch }] = createResource(api.people);
    const [topics, { refetch: refetchTopics }] = createResource(api.topics);
    const [busy, setBusy] = createSignal(false);
    const [error, setError] = createSignal('');
    const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);
    const [stopped, setStopped] = createSignal('');

    let alive = true;
    onCleanup(() => (alive = false));

    const ready = () => (data.state === 'ready' ? data() : undefined);
    const off = () => {
        const d = ready();
        return d && !d.available ? d : undefined;
    };
    const ok = () => {
        const d = ready();
        return d && d.available ? d : undefined;
    };

    // Entries without a mood analysis yet are read one at a time, then the comparison is redone.
    let filling = false;
    createEffect(() => {
        const d = ok();
        if (!d || !d.mood_available || !d.missing.length || filling) return;
        filling = true;
        void (async () => {
            const ids = d.missing;
            setProgress({ done: 0, total: ids.length });
            for (const [k, id] of ids.entries()) {
                if (!alive) return;
                try {
                    const a = await api.analysis(id, ['mood', 'topics']);
                    if (!a.available) {
                        setStopped(a.reason);
                        break;
                    }
                } catch (e) {
                    setStopped((e as Error).message);
                    break;
                }
                setProgress({ done: k + 1, total: ids.length });
            }
            if (!alive) return;
            setProgress(null);
            await Promise.all([refetch(), refetchTopics()]);
            filling = false;
        })();
    });

    const act = async (fn: () => Promise<void>) => {
        setBusy(true);
        setError('');
        try {
            await fn();
            await refetch();
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setBusy(false);
        }
    };

    return (
        <>
            <h1 class="page-title">People & topics</h1>
            <Switch>
                <Match when={data.error}>
                    <p class="notice">{data.error.message}</p>
                </Match>
                <Match when={off()}>
                    {(d) => <p class="mood-note">Names can't be found yet: {d().reason}</p>}
                </Match>
                <Match when={ok() && ok()!.people.length === 0}>
                    <div class="empty">
                        <p>No names in your finished entries yet. When you write about someone, they show up here.</p>
                        <A href="/" class="btn btn-primary">Start writing</A>
                    </div>
                    <Hidden data={ok()!} busy={busy()} act={act} />
                    <Topics data={topics.state === 'ready' || topics.state === 'refreshing' ? topics() : undefined} />
                </Match>
                <Match when={ok()}>
                    {(d) => (
                        <>
                            <h2 class="section-title">People</h2>
                            <p class="lede">
                                Names found in your finished entries. If one is wrong, merge two names for the same
                                person or mark it as not a person.
                            </p>
                            <Show when={!d().mood_available}>
                                <p class="mood-note">No mood comparison: {d().mood_reason}</p>
                            </Show>
                            <Show when={progress()}>
                                {(p) => (
                                    <p class="mood-note mood-pending" aria-live="polite">
                                        Reading entries for mood: {p().done} of {p().total}
                                    </p>
                                )}
                            </Show>
                            <Show when={stopped()}>
                                <p class="mood-note">Stopped reading entries: {stopped()}</p>
                            </Show>
                            <Show when={error()}>
                                <p class="notice" role="alert">{error()}</p>
                            </Show>

                            <ul class="people">
                                <For each={d().people}>
                                    {(p) => (
                                        <li class="person">
                                            <div class="person-head">
                                                <h2 class="person-name">{p.name}</h2>
                                                <span class="meta">
                                                    {plural(p.count, 'entry')}, last on {dayMonth(p.last)}
                                                </span>
                                            </div>
                                            <Show when={d().mood_available}>
                                                <MoodLine name={p.name} mood={p.mood} minN={d().min_n} />
                                            </Show>
                                            <Show when={p.merged.length}>
                                                <p class="person-merged">
                                                    Also counted here:{' '}
                                                    <For each={p.merged}>
                                                        {(k, i) => (
                                                            <>
                                                                {i() > 0 ? ', ' : ''}
                                                                {k}{' '}
                                                                <button
                                                                    class="link-btn"
                                                                    disabled={busy()}
                                                                    onClick={() => act(() => api.unmergePerson(k))}
                                                                >
                                                                    separate
                                                                </button>
                                                            </>
                                                        )}
                                                    </For>
                                                </p>
                                            </Show>
                                            <details class="person-entries">
                                                <summary>Entries</summary>
                                                <ul>
                                                    <For each={p.entries}>
                                                        {(e) => (
                                                            <li>
                                                                <A href={`/entries/${e.id}`}>{e.title || 'Untitled'}</A>{' '}
                                                                <span class="meta">{dayMonth(e.created_at)}</span>
                                                            </li>
                                                        )}
                                                    </For>
                                                </ul>
                                            </details>
                                            <div class="person-actions">
                                                <Show when={d().people.length > 1}>
                                                    <label class="person-merge">
                                                        <span class="visually-hidden">Same person as</span>
                                                        <select
                                                            class="input"
                                                            disabled={busy()}
                                                            onChange={(ev) => {
                                                                const into = ev.currentTarget.value;
                                                                ev.currentTarget.value = '';
                                                                if (into) void act(() => api.mergePerson(p.key, into));
                                                            }}
                                                        >
                                                            <option value="">Same person as…</option>
                                                            <For each={d().people.filter((o) => o.key !== p.key)}>
                                                                {(o) => <option value={o.key}>{o.name}</option>}
                                                            </For>
                                                        </select>
                                                    </label>
                                                </Show>
                                                <button
                                                    class="btn"
                                                    disabled={busy()}
                                                    onClick={() => act(() => api.hidePerson(p.key, true))}
                                                >
                                                    Not a person
                                                </button>
                                            </div>
                                        </li>
                                    )}
                                </For>
                            </ul>

                            <Hidden data={d()} busy={busy()} act={act} />

                            <Topics data={topics.state === 'ready' || topics.state === 'refreshing' ? topics() : undefined} />

                            <details class="mood-about">
                                <summary>How this is worked out</summary>
                                <p>
                                    Names come from spaCy, an English language-analysis library ({d().model}), plus a
                                    short list of family words like "mum" and "my brother". It misses some names and
                                    mistakes some words for names, which is why you can correct it.
                                </p>
                                <p>
                                    For the comparison, each entry's mood is the average of its sentences, as on the
                                    Timeline. Entries mentioning a person are compared with all your other entries,
                                    only when there are at least {d().min_n} of each. A difference is shown only if a
                                    shuffle test says it's unlikely to be chance, after correcting for comparing many
                                    people at once (Benjamini–Hochberg). It describes the wording of your entries, not
                                    the person, and it can't say why.
                                </p>
                                <p>
                                    Topics are Lemotif's 11 everyday topics. A model trained on Lemotif's short diary
                                    texts reads each entry two sentences at a time and keeps the topics it is fairly
                                    sure of. You can add or remove topics on any entry; your changes count here.
                                    Topics are compared the same way as people, corrected separately.
                                </p>
                            </details>
                        </>
                    )}
                </Match>
            </Switch>
        </>
    );
}

function Hidden(props: { data: { hidden: { key: string; name: string }[] }; busy: boolean; act: (fn: () => Promise<void>) => Promise<void> }) {
    return (
        <Show when={props.data.hidden.length}>
            <section class="people-hidden" aria-labelledby="hidden-title">
                <h2 id="hidden-title">Marked as not a person</h2>
                <p>
                    <For each={props.data.hidden}>
                        {(h, i) => (
                            <>
                                {i() > 0 ? ', ' : ''}
                                {h.name}{' '}
                                <button class="link-btn" disabled={props.busy} onClick={() => props.act(() => api.hidePerson(h.key, false))}>
                                    undo
                                </button>
                            </>
                        )}
                    </For>
                </p>
            </section>
        </Show>
    );
}

function Topics(props: { data: import('../lib/api').TopicsData | undefined }) {
    return (
        <Show when={props.data}>
            {(d) => {
                const t = d();
                return t.available ? (
                    <section class="topics-section" aria-labelledby="topics-title">
                        <h2 id="topics-title" class="section-title">Topics</h2>
                        <Show
                            when={t.topics.length}
                            fallback={<p class="mood-note">No topics found in your read entries yet.</p>}
                        >
                            <ul class="people">
                                <For each={t.topics}>
                                    {(g: TopicGroup) => (
                                        <li class="person">
                                            <div class="person-head">
                                                <h3 class="person-name">{TopicTitle(g.topic)}</h3>
                                                <span class="meta">
                                                    {plural(g.count, 'entry')}
                                                    {g.last ? `, last on ${dayMonth(g.last)}` : ''}
                                                </span>
                                            </div>
                                            <Show when={t.mood_available}>
                                                <MoodLine name={topicName(g.topic)} mood={g.mood} minN={t.min_n} them="it" />
                                            </Show>
                                            <details class="person-entries">
                                                <summary>Entries</summary>
                                                <ul>
                                                    <For each={g.entries}>
                                                        {(e) => (
                                                            <li>
                                                                <A href={`/entries/${e.id}`}>{e.title || 'Untitled'}</A>{' '}
                                                                <span class="meta">{dayMonth(e.created_at)}</span>
                                                            </li>
                                                        )}
                                                    </For>
                                                </ul>
                                            </details>
                                        </li>
                                    )}
                                </For>
                            </ul>
                        </Show>
                    </section>
                ) : (
                    <section class="topics-section">
                        <h2 class="section-title">Topics</h2>
                        <p class="mood-note">No topics: {t.reason}</p>
                    </section>
                );
            }}
        </Show>
    );
}
