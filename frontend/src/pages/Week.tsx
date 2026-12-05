import { A, useNavigate, useSearchParams } from '@solidjs/router';
import { createEffect, createResource, createSignal, For, Match, onCleanup, Show, Switch } from 'solid-js';
import { api, type Week as WeekData, type WeekPrompt } from '../lib/api';
import { plural } from '../lib/dates';
import { topicName } from '../lib/topics';
import LoopNote from '../components/LoopNote';

/*
 * F12 weekly reflection: one week (Monday to Sunday) next to the 4 weeks before it, and one
 * writing prompt picked by a fixed rule (app/weekly.py). Everything is descriptive: a week has
 * too few entries for a test, so the mood line gives both sizes and an effect size.
 */

const tzOffset = () => -new Date().getTimezoneOffset();
const shift = (iso: string, days: number) => {
    const d = new Date(`${iso}T00:00:00Z`);
    d.setUTCDate(d.getUTCDate() + days);
    return d.toISOString().slice(0, 10);
};
const dayMonth = (iso: string) =>
    new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { day: 'numeric', month: 'long' });
const signed = (x: number, digits = 2) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(digits);
const quoted = (words: string[]) => words.map((w) => `“${w}”`).join(', ');

const SOURCES = {
    distanced: {
        label: 'Kross et al. on distanced self-talk',
        url: 'https://journals.sagepub.com/doi/abs/10.1177/2167702620951539',
    },
    friend: {
        label: 'How Would You Treat a Friend? (Greater Good in Action)',
        url: 'https://ggia.berkeley.edu/practice/how_would_you_treat_a_friend',
    },
    expressive: {
        label: 'Frattaroli (2006), expressive writing meta-analysis',
        url: 'https://Www.Gwern.net/doc/psychology/2006-frattaroli.pdf',
    },
};

function promptText(p: WeekPrompt): { text: string; why: string } {
    switch (p.kind) {
        case 'distanced': {
            return {
                text: p.name
                    ? `Pick a moment from “${p.entry.title || 'Untitled'}” that still bothers you. Retell it in the third person, with your name instead of “I”: what happened to ${p.name}, and why might ${p.name} have felt that way?`
                    : `Pick a moment from “${p.entry.title || 'Untitled'}” that still bothers you. Retell it in the third person, with your own name instead of “I”: what happened, and why might they have felt that way?`,
                why: 'This week’s entries read less pleasant than the 4 weeks before.',
            };
        }
        case 'friend':
            return {
                text: 'Think of something this week you were hard on yourself about. If a close friend had written it, what would you tell them? Write that to yourself, in the same tone.',
                why: `You used absolutist words${p.words.length ? ` (${quoted(p.words)})` : ''} more often than in the 30 days before.`,
            };
        case 'expressive':
            return {
                text: p.topic
                    ? `You wrote about ${topicName(p.topic)} in ${p.count} entries this week. Spend 15 minutes on it: what you think and feel about it, and why.`
                    : 'Spend 15 minutes on what has been on your mind most this week: what you think and feel about it, and why.',
                why: 'Nothing this week matched the other two prompts, so this is open writing about thoughts and feelings.',
            };
    }
}

function Counted(props: { items: { label: string; count: number; new: boolean }[] }) {
    return (
        <ul class="week-list">
            <For each={props.items}>
                {(x) => (
                    <li>
                        <span class="week-item">{x.label}</span>
                        <Show when={x.count > 1}>
                            <span class="week-count"> ×{x.count}</span>
                        </Show>
                        <Show when={x.new}>
                            <span class="week-new"> new</span>
                        </Show>
                    </li>
                )}
            </For>
        </ul>
    );
}

export default function Week() {
    const [params, setParams] = useSearchParams<{ start?: string }>();
    const navigate = useNavigate();
    const [data, { refetch }] = createResource(
        () => params.start ?? '',
        (start) => api.week(start || null, tzOffset()),
    );
    // F9: current loops (newest entry in the last week); shown only on this week's page.
    const [loops, { refetch: reloadLoops }] = createResource(() => api.loops());
    const currentLoops = () => {
        const l = loops.state === 'ready' || loops.state === 'refreshing' ? loops() : undefined;
        return l && l.available ? l : undefined;
    };
    const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);
    const [stopped, setStopped] = createSignal('');

    let alive = true;
    onCleanup(() => (alive = false));
    const ready = (): WeekData | undefined =>
        data.state === 'ready' || data.state === 'refreshing' ? data() : undefined;

    // Entries in these 5 weeks without a mood analysis are read one by one, then the page reloads.
    let filling = false;
    createEffect(() => {
        const d = ready();
        if (!d || !d.mood.available || !d.missing.length || filling || stopped()) return;
        filling = true;
        void (async () => {
            setProgress({ done: 0, total: d.missing.length });
            for (const [k, id] of d.missing.entries()) {
                if (!alive) return;
                try {
                    const a = await api.analysis(id, ['mood', 'topics']);
                    if (!a.available) { setStopped(a.reason); break; }
                } catch (e) {
                    setStopped((e as Error).message);
                    break;
                }
                setProgress({ done: k + 1, total: d.missing.length });
            }
            if (!alive) return;
            setProgress(null);
            await Promise.all([refetch(), reloadLoops()]);
            filling = false;
        })();
    });

    const go = (start: string | null) => setParams({ start: start ?? undefined });
    const write = (text: string) => navigate('/', { state: { prompt: text } });

    return (
        <Switch>
            <Match when={data.error}>
                <h1 class="page-title">Week</h1>
                <p class="notice">{data.error.message}</p>
            </Match>
            <Match when={ready()}>
                {(w) => {
                    const isCurrent = () => w().start === w().current;
                    const weeks = () => w().baseline_weeks;
                    const p = () => promptText(w().prompt);
                    return (
                        <>
                            <h1 class="page-title">{isCurrent() ? 'This week' : `Week of ${dayMonth(w().start)}`}</h1>
                            <div class="week-nav">
                                <button
                                    class="link-btn"
                                    onClick={() => go(shift(w().start, -7))}
                                    disabled={!w().earliest || w().start <= w().earliest!}
                                >
                                    Earlier week
                                </button>
                                <span class="week-range">
                                    {dayMonth(w().start)} – {dayMonth(w().end)}
                                </span>
                                <Show when={!isCurrent()}>
                                    <button class="link-btn" onClick={() => go(shift(w().start, 7) >= w().current ? null : shift(w().start, 7))}>
                                        Later week
                                    </button>
                                </Show>
                            </div>
                            <p class="lede week-lede">
                                <Show
                                    when={w().writing.entries > 0}
                                    fallback={<>No finished entries this week.</>}
                                >
                                    {plural(w().writing.entries, 'entry')} on {plural(w().writing.days, 'day')},{' '}
                                    {plural(w().writing.words, 'word')}.
                                </Show>{' '}
                                Compared with the {weeks()} weeks before ({plural(w().writing.baseline_entries, 'entry')}).
                            </p>

                            <Show when={progress()}>
                                {(pr) => <p class="mood-note">Reading entries… {pr().done} of {pr().total}</p>}
                            </Show>
                            <Show when={stopped()}>
                                <p class="mood-note">Some entries couldn’t be read: {stopped()}</p>
                            </Show>

                            <section class="week-section">
                                <h2 class="section-title">Mood</h2>
                                <Switch>
                                    <Match when={!w().mood.available}>
                                        <p class="mood-note">Mood can’t be read yet: {w().mood.reason}</p>
                                    </Match>
                                    <Match when={w().mood.comparison === null}>
                                        <p class="person-mood is-quiet">
                                            Comparing needs at least {w().mood.min_week} read entries this week and{' '}
                                            {w().mood.min_baseline} in the {weeks()} weeks before; there are{' '}
                                            {w().mood.week_n} and {w().mood.baseline_n}.
                                        </p>
                                    </Match>
                                    <Match when={w().mood.comparison}>
                                        {(c) => (
                                            <p class="person-mood">
                                                <Show
                                                    when={c() !== 'about the same'}
                                                    fallback={<>This week’s entries read about the same as the {weeks()} weeks before.</>}
                                                >
                                                    This week’s entries read <strong>{c()}</strong> than the {weeks()} weeks before.
                                                </Show>
                                                <span class="person-stats">
                                                    Difference {signed(w().mood.diff!)} on the 1–5 scale
                                                    <Show when={w().mood.g != null}>, effect size g = {signed(w().mood.g!, 1)}</Show>;{' '}
                                                    {w().mood.week_n} read this week, {w().mood.baseline_n} before. A week is too few
                                                    entries for a significance test, so this is a description only.
                                                </span>
                                            </p>
                                        )}
                                    </Match>
                                </Switch>
                                <Show when={w().lowest}>
                                    {(l) => (
                                        <p class="person-entries">
                                            Least pleasant this week: <A href={`/entries/${l().id}`}>{l().title || 'Untitled'}</A>
                                        </p>
                                    )}
                                </Show>
                                <Show when={w().mood.available}>
                                    <p class="person-entries">
                                        The mood model reads wording, so negated or resolved feelings (“not angry anymore”) can
                                        read as unpleasant.
                                    </p>
                                </Show>
                            </section>

                            <section class="week-section">
                                <h2 class="section-title">Feelings you named</h2>
                                <Show
                                    when={w().feelings.length}
                                    fallback={<p class="person-mood is-quiet">None named this week.</p>}
                                >
                                    <Counted items={w().feelings.map((f) => ({ label: f.word, count: f.count, new: f.new }))} />
                                    <Show when={w().feelings.some((f) => f.new)}>
                                        <p class="person-entries">“New” means you hadn’t used the word before.</p>
                                    </Show>
                                </Show>
                            </section>

                            <section class="week-section">
                                <h2 class="section-title">Topics</h2>
                                <Show when={w().topics} fallback={<p class="mood-note">{w().topics_reason}</p>}>
                                    {(t) => (
                                        <Show when={t().length} fallback={<p class="person-mood is-quiet">No topics found this week.</p>}>
                                            <Counted items={t().map((x) => ({ label: topicName(x.topic), count: x.count, new: x.new }))} />
                                            <Show when={t().some((x) => x.new)}>
                                                <p class="person-entries">“New” means not in your entries from the {weeks()} weeks before.</p>
                                            </Show>
                                        </Show>
                                    )}
                                </Show>
                            </section>

                            <section class="week-section">
                                <h2 class="section-title">People</h2>
                                <Show when={w().people} fallback={<p class="mood-note">Names can’t be found yet: {w().people_reason}</p>}>
                                    {(ppl) => (
                                        <Show when={ppl().length} fallback={<p class="person-mood is-quiet">No names this week.</p>}>
                                            <Counted items={ppl().map((x) => ({ label: x.name, count: x.count, new: x.new }))} />
                                        </Show>
                                    )}
                                </Show>
                                <Show when={(w().people ?? []).some((x) => x.new)}>
                                    <p class="person-entries">“New” means not in your entries from the {weeks()} weeks before.</p>
                                </Show>
                            </section>

                            <section class="week-section">
                                <h2 class="section-title">Words</h2>
                                <Show when={w().markers} fallback={<p class="person-mood is-quiet">No entries to count.</p>}>
                                    {(m) => (
                                        <Switch>
                                            <Match when={!m().compared}>
                                                <p class="person-mood is-quiet">
                                                    Comparing needs {m().min_words}+ words this week and {m().min_baseline_entries} entries of{' '}
                                                    {m().min_words}+ words in the 30 days before.
                                                </p>
                                            </Match>
                                            <Match when={!m().changed.length}>
                                                <p class="person-mood is-quiet">Your use of I/me, my, absolutist words and your own name was as usual.</p>
                                            </Match>
                                            <Match when={true}>
                                                <For each={m().changed}>
                                                    {(x) => (
                                                        <p class="person-mood">
                                                            {x.label}: <strong>{x.comparison}</strong> than in the 30 days before.
                                                            <span class="person-stats">
                                                                {x.per_100.toFixed(1)} per 100 words this week, usually{' '}
                                                                {x.baseline.mean_per_100.toFixed(1)} ({x.baseline.entries} entries).
                                                                <Show when={x.words.length}> Words: {quoted(x.words.slice(0, 5).map((y) => y.word))}.</Show>
                                                            </span>
                                                        </p>
                                                    )}
                                                </For>
                                            </Match>
                                        </Switch>
                                    )}
                                </Show>
                            </section>

                            <Show when={isCurrent() && currentLoops()}>
                                {(l) => (
                                    <For each={l().loops}>
                                        {(loop) => <LoopNote loop={loop} settings={l().settings} changed={() => reloadLoops()} />}
                                    </For>
                                )}
                            </Show>

                            <section class="week-prompt">
                                <h2 class="section-title">A prompt for this week</h2>
                                <p class="week-prompt-text">{p().text}</p>
                                <p class="person-entries">
                                    {p().why} Based on{' '}
                                    <a href={SOURCES[w().prompt.kind].url} target="_blank" rel="noreferrer">
                                        {SOURCES[w().prompt.kind].label}
                                    </a>
                                    . Prompts like these help a little on average; skip one that doesn’t fit.
                                </p>
                                <button class="btn btn-primary" onClick={() => write(p().text)}>Write about this</button>
                            </section>
                        </>
                    );
                }}
            </Match>
            <Match when={true}>
                <h1 class="page-title">This week</h1>
                <p class="mood-note">Loading…</p>
            </Match>
        </Switch>
    );
}
