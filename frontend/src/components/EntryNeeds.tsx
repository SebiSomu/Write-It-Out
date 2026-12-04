import { createSignal, For, Show } from 'solid-js';
import { api, type EntryNeeds as Needs, type NeedView } from '../lib/api';

/*
 * F10 (experimental): Self-Determination Theory needs, by zero-shot NLI against the BPNSFS
 * questionnaire items. Nothing is trained on journal text and nothing has been tested on it, so
 * each need is shown as a question with the sentence behind it. The writer's answers are stored
 * and, per need, move its threshold once there are enough of them (backend/app/needs.py).
 */
export const NEEDS: Record<string, { name: string; about: string; need: string }> = {
    autonomy_satisfied: { name: 'Free to choose', about: 'doing things because you want to', need: 'autonomy' },
    autonomy_frustrated: { name: 'Pressured', about: 'doing things because you have to', need: 'autonomy' },
    competence_satisfied: { name: 'Capable', about: 'feeling able to do things well', need: 'competence' },
    competence_frustrated: { name: 'Doubting yourself', about: 'feeling you can’t do things well', need: 'competence' },
    relatedness_satisfied: { name: 'Connected', about: 'close to people who care about you', need: 'relatedness' },
    relatedness_frustrated: { name: 'Left out', about: 'distant from or rejected by people who matter', need: 'relatedness' },
};
const ORDER = Object.keys(NEEDS);

export default function EntryNeeds(props: {
    entryId: number;
    body: string;
    found: Needs;
    view: NeedView;
    highlight: (range: { start: number; end: number } | null) => void;
    changed: () => unknown;
}) {
    const [busy, setBusy] = createSignal(false);
    const labels = () => ORDER.filter((l) => props.found.labels[l]);
    const answer = (l: string) => props.view.answers[l];
    const th = (l: string) => props.view.thresholds[l];
    const above = (l: string) => props.found.labels[l].score >= th(l).threshold;
    const shown = () => labels().filter((l) => answer(l) === true || (above(l) && answer(l) !== false));
    const rejected = () => labels().filter((l) => answer(l) === false);
    const others = () => labels().filter((l) => !shown().includes(l) && answer(l) !== false);

    const set = async (label: string, fits: boolean | null) => {
        setBusy(true);
        try {
            await api.answerNeed(props.entryId, label, fits);
            props.highlight(null);
            await props.changed();
        } finally {
            setBusy(false);
        }
    };

    // Needs that point at the same sentence share one quote.
    const groups = () => {
        const out: { start: number; end: number; labels: string[] }[] = [];
        for (const l of shown()) {
            const { start, end } = props.found.labels[l];
            const g = out.find((x) => x.start === start && x.end === end);
            if (g) g.labels.push(l);
            else out.push({ start, end, labels: [l] });
        }
        return out;
    };
    const fitted = () => labels().filter((l) => th(l).source === 'yours');

    return (
        <section class="needs">
            <h2 class="mood-title">
                Needs <span class="patterns-tag">experimental</span>
            </h2>
            <p class="mood-note patterns-lede">
                Three needs that keep coming up in research on wellbeing: choosing for yourself, feeling capable, and
                feeling close to people. A sentence here may read like one was met, or wasn’t. Is that right?
            </p>
            <Show when={shown().length} fallback={<p class="mood-note">No need stood out in this entry.</p>}>
                <ul class="pattern-list">
                    <For each={groups()}>
                        {(g) => (
                            <li
                                class="pattern"
                                onMouseEnter={() => props.highlight({ start: g.start, end: g.end })}
                                onMouseLeave={() => props.highlight(null)}
                            >
                                <p class="pattern-quote">“{props.body.slice(g.start, g.end)}”</p>
                                <For each={g.labels}>
                                    {(l) => (
                                        <div class="need-row">
                                            <p class="pattern-name">
                                                {NEEDS[l].name}? <span class="pattern-about">{NEEDS[l].about}</span>
                                            </p>
                                            <Show
                                                when={answer(l) === undefined}
                                                fallback={
                                                    <p class="mood-note need-answered">
                                                        You said this fits.{' '}
                                                        <button class="link-btn" disabled={busy()} onClick={() => set(l, null)}>
                                                            Undo
                                                        </button>
                                                    </p>
                                                }
                                            >
                                                <div class="need-actions">
                                                    <button class="link-btn" disabled={busy()} onClick={() => set(l, true)}>
                                                        Fits
                                                    </button>
                                                    <button class="link-btn" disabled={busy()} onClick={() => set(l, false)}>
                                                        Doesn’t fit
                                                    </button>
                                                </div>
                                            </Show>
                                        </div>
                                    )}
                                </For>
                            </li>
                        )}
                    </For>
                </ul>
            </Show>
            <Show when={rejected().length}>
                <p class="mood-note">
                    Marked as not fitting:{' '}
                    <For each={rejected()}>
                        {(l, i) => (
                            <>
                                {i() ? ', ' : ''}
                                {NEEDS[l].name} (
                                <button class="link-btn" disabled={busy()} onClick={() => set(l, null)}>
                                    undo
                                </button>
                                )
                            </>
                        )}
                    </For>
                </p>
            </Show>
            <Show when={others().length}>
                <details class="needs-more">
                    <summary>Something else fits?</summary>
                    <ul class="needs-others">
                        <For each={others()}>
                            {(l) => (
                                <li>
                                    <span>
                                        {NEEDS[l].name} <span class="pattern-about">{NEEDS[l].about}</span>
                                    </span>
                                    <button class="link-btn" disabled={busy()} onClick={() => set(l, true)}>
                                        This fits
                                    </button>
                                </li>
                            )}
                        </For>
                    </ul>
                </details>
            </Show>
            <details class="loop-how">
                <summary>How this works</summary>
                <p>
                    Each sentence is compared with the 24 statements of a validated questionnaire on these needs (the
                    BPNSFS,{' '}
                    <a href="https://doi.org/10.1007/s11031-014-9450-1" target="_blank" rel="noreferrer">
                        Chen et al. 2015
                    </a>
                    ), such as “I feel pressured to do too many things”. A language model trained to judge whether one
                    sentence implies another gives each need a score; the entry’s score is its best sentence. The model
                    has never seen journal entries and hasn’t been tested on them.
                </p>
                <p>
                    A need is shown when its score passes a threshold. Every need starts at{' '}
                    {props.found.default_threshold.toFixed(2)}, a choice rather than a measured value. After{' '}
                    {props.view.min_answers} answers on a need, with at least {props.view.min_each} of each kind, its
                    threshold moves to the one that agrees best with your answers.
                </p>
                <Show
                    when={fitted().length}
                    fallback={<p>No need has enough answers yet, so all use the starting threshold.</p>}
                >
                    <ul>
                        <For each={fitted()}>
                            {(l) => (
                                <li>
                                    {NEEDS[l].name}: {th(l).threshold.toFixed(2)}, from your {th(l).answers} answers;
                                    it agrees with {Math.round((th(l).agrees ?? 0) * 100)}% of them (the starting
                                    threshold agreed with {Math.round((th(l).agrees_default ?? 0) * 100)}%).
                                </li>
                            )}
                        </For>
                    </ul>
                </Show>
            </details>
        </section>
    );
}
