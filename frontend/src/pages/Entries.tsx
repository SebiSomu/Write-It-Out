import { A } from '@solidjs/router';
import { createResource, For, Match, Switch } from 'solid-js';
import { api, type EntrySummary } from '../lib/api';
import { monthYear, plural, time, weekdayShort } from '../lib/dates';

function byMonth(entries: EntrySummary[]) {
    const groups = new Map<string, EntrySummary[]>();
    for (const e of entries) {
        const key = monthYear(new Date(e.created_at));
        groups.set(key, [...(groups.get(key) ?? []), e]);
    }
    return [...groups.entries()];
}

export default function Entries() {
    const [entries] = createResource(() => api.list());

    return (
        <>
            <h1 class="page-title">Entries</h1>
            <Switch>
                <Match when={entries.error}>
                    <p class="notice">{entries.error.message}</p>
                </Match>
                <Match when={entries()?.length === 0}>
                    <div class="empty">
                        <p>Nothing written yet.</p>
                        <A href="/" class="btn btn-primary">Start writing</A>
                    </div>
                </Match>
                <Match when={entries()}>
                    <For each={byMonth(entries()!)}>
                        {([month, items]) => (
                            <section class="month" aria-labelledby={`m-${month}`}>
                                <h2 id={`m-${month}`}>{month}</h2>
                                <ul class="entry-list">
                                    <For each={items}>
                                        {(e) => {
                                            const d = new Date(e.created_at);
                                            const href = e.status === 'draft' ? `/entries/${e.id}/edit` : `/entries/${e.id}`;
                                            return (
                                                <li class="entry-row">
                                                    <A href={href}>
                                                        <span class="day">
                                                            {d.getDate()}
                                                            <span class="weekday">{weekdayShort(d)}</span>
                                                        </span>
                                                        <span>
                                                            {e.title && <p class="entry-title">{e.title}</p>}
                                                            <p class="excerpt">{e.excerpt || (e.title ? '' : 'Empty entry')}</p>
                                                            <div class="meta">
                                                                {time(d)}, {plural(e.word_count, 'word')}
                                                                {e.feeling && <>, felt {e.feeling}</>}
                                                                {e.status === 'draft' && <span class="draft-tag">, unfinished</span>}
                                                            </div>
                                                        </span>
                                                    </A>
                                                </li>
                                            );
                                        }}
                                    </For>
                                </ul>
                            </section>
                        )}
                    </For>
                </Match>
            </Switch>
        </>
    );
}
