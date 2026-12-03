import { A } from '@solidjs/router';
import { createResource, For, Match, Show, Switch } from 'solid-js';
import { api } from '../lib/api';
import { monthYear, plural } from '../lib/dates';

const monthLabel = (key: string) => {
    const [y, m] = key.split('-').map(Number);
    return monthYear(new Date(y, m - 1, 1));
};

const ENTROPY_HELP =
    'Shannon entropy of your word choices, in bits. 0 means the same word every time; ' +
    'higher means your choices were spread over more words more evenly. Shown from 5 feelings up.';

export default function Feelings() {
    const [stats] = createResource(() => api.vocabularyStats(-new Date().getTimezoneOffset()));

    return (
        <>
            <h1 class="page-title">Feeling words</h1>
            <Switch>
                <Match when={stats.error}>
                    <p class="notice">{stats.error.message}</p>
                </Match>
                <Match when={stats()?.total.labels === 0}>
                    <div class="empty">
                        <p>No feelings named yet. When you finish an entry, pick a word for how it felt and it shows up here.</p>
                        <A href="/" class="btn btn-primary">Start writing</A>
                    </div>
                </Match>
                <Match when={stats()}>
                    {(s) => (
                        <>
                            <p class="lede">
                                {plural(s().total.labels, 'feeling')} named with {plural(s().total.distinct, 'different word')}.
                            </p>
                            <For each={s().months}>
                                {(m, i) => (
                                    <section class="month vocab-month" aria-labelledby={`v-${m.month}`}>
                                        <h2 id={`v-${m.month}`}>{monthLabel(m.month)}</h2>
                                        <p class="meta">
                                            {plural(m.labels, 'feeling')}, {plural(m.distinct, 'different word')}
                                            <Show when={m.entropy_bits !== null}>
                                                , <abbr title={ENTROPY_HELP}>variety {m.entropy_bits!.toFixed(2)} bits</abbr>
                                            </Show>
                                        </p>
                                        <ul class="vocab-words">
                                            <For each={m.words}>
                                                {(w) => (
                                                    <li>
                                                        {w.word}
                                                        <Show when={w.count > 1}><span class="vocab-count">×{w.count}</span></Show>
                                                    </li>
                                                )}
                                            </For>
                                        </ul>
                                        <Show when={m.new_words.length && i() < s().months.length - 1}>
                                            <p class="vocab-new">New to you: {m.new_words.join(', ')}</p>
                                        </Show>
                                    </section>
                                )}
                            </For>
                        </>
                    )}
                </Match>
            </Switch>
        </>
    );
}
