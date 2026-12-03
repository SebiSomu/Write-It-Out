import { createResource, For, Show } from 'solid-js';
import { api, type Marker } from '../lib/api';

const per100 = (n: number) => n.toFixed(1);

function comparison(m: Marker) {
    if (!m.baseline || !m.comparison) return null;
    const usual = `usually ${per100(m.baseline.mean_per_100)} per 100 words`;
    if (m.comparison === 'usual') return `About your usual (${usual})`;
    return `${m.comparison === 'higher' ? 'More' : 'Less'} than your usual (${usual})`;
}

/** F7: word counts for one entry, each set against the writer's own last 30 days. */
export default function Markers(props: { entryId: number }) {
    const [data] = createResource(() => props.entryId, api.markers);

    return (
        <Show when={data()}>
            {(d) => (
                <section class="markers" aria-labelledby="markers-h">
                    <h2 id="markers-h" class="feeling-group-label">Language</h2>
                    <Show when={!d().markers.some((m) => m.baseline)}>
                        <p class="markers-note">
                            Comparisons start once you have {d().min_baseline_entries} entries of {d().min_words}+ words in the last 30 days.
                        </p>
                    </Show>
                    <Show when={d().words < d().min_words && d().markers.some((m) => m.baseline)}>
                        <p class="markers-note">This entry is under {d().min_words} words, so it isn’t compared.</p>
                    </Show>
                    <dl class="marker-list">
                        <For each={d().markers}>
                            {(m) => (
                                <div class="marker">
                                    <dt>{m.label}</dt>
                                    <dd>
                                        <span class="marker-count">
                                            {m.count === 0 ? 'None' : `${m.count} (${per100(m.per_100)} per 100 words)`}
                                        </span>
                                        <Show when={comparison(m)}>
                                            {(c) => <span class="marker-compare" data-trend={m.comparison}>{c()}</span>}
                                        </Show>
                                        <Show when={m.words.length}>
                                            <span class="marker-words">
                                                {m.words.map((w) => (w.count > 1 ? `${w.word} ×${w.count}` : w.word)).join(', ')}
                                            </span>
                                        </Show>
                                    </dd>
                                </div>
                            )}
                        </For>
                    </dl>
                    <details class="markers-about">
                        <summary>About these counts</summary>
                        <p>
                            These are word counts, not judgements. Studies found small differences in these words between groups
                            of people; that says nothing about one person or one entry, so each count is only set against your own
                            writing from the 30 days before.
                        </p>
                        <ul>
                            <li><b>I and me</b> are counted apart from <b>my and mine</b>, because research on pronouns found
                                different patterns for them (Tackman et al., 2019).</li>
                            <li><b>Absolutist words</b> are the 19 words of Al-Mosaiwi &amp; Johnstone (2018), such as
                                always, never, nothing and completely. “Not always”, “almost completely” and “hello everyone” don’t count.</li>
                            <li><b>Your own name</b> counts when you write about yourself by name, a form of distanced self-talk
                                (Orvell, Kross et al., 2021). Set your first name in Settings to turn it on.</li>
                        </ul>
                    </details>
                </section>
            )}
        </Show>
    );
}
