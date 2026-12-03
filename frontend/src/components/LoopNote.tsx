import { A, useNavigate } from '@solidjs/router';
import { createSignal, For, Show } from 'solid-js';
import { api, type Loop, type LoopSettings } from '../lib/api';
import { longDate, plural } from '../lib/dates';

/*
 * F9 (experimental): you keep coming back to the same thing, the entries read unpleasant, and
 * they have few cause or planning words. A heuristic with chosen settings (app/loops.py), so it
 * offers a prompt and says how it decided; "Not a loop" keeps those entries out from then on.
 */
export default function LoopNote(props: {
    loop: Loop;
    settings: LoopSettings;
    current?: number;
    changed: () => unknown;
}) {
    const navigate = useNavigate();
    const [busy, setBusy] = createSignal(false);
    const ids = () => props.loop.entries.map((e) => e.id);
    const n = () => props.loop.entries.length;
    const span = () => (props.loop.days ? plural(props.loop.days, 'day') : 'one day');

    const dismiss = async () => {
        setBusy(true);
        try {
            await api.fixLoop(ids(), true);
            await props.changed();
        } finally {
            setBusy(false);
        }
    };

    return (
        <section class="loop">
            <h2 class="mood-title">
                Coming back to the same thing <span class="patterns-tag">experimental</span>
            </h2>
            <p class="loop-lede">
                {n()} entries in {span()} share words like{' '}
                <For each={props.loop.shared}>
                    {(w, i) => <>{i() ? ', ' : ''}<span class="loop-word">{w}</span></>}
                </For>
                . All of them read less pleasant than neutral, and they use fewer cause or planning words than your
                other entries ({props.loop.action.per_100.toFixed(1)} vs. {props.loop.action.baseline_median.toFixed(1)} per
                100 words).
            </p>
            <ul class="loop-entries">
                <For each={props.loop.entries}>
                    {(e) => (
                        <li>
                            <Show when={e.id !== props.current} fallback={<span>{longDate(new Date(e.created_at))} (this entry)</span>}>
                                <A href={`/entries/${e.id}`}>{longDate(new Date(e.created_at))}</A>
                            </Show>
                            <Show when={e.title}> <span class="loop-title">{e.title}</span></Show>
                        </li>
                    )}
                </For>
            </ul>
            <p class="week-prompt-text">{props.loop.prompt}</p>
            <div class="loop-actions">
                <button class="btn btn-primary" onClick={() => navigate('/', { state: { prompt: props.loop.prompt } })}>
                    Write about this
                </button>
                <button class="link-btn" disabled={busy()} onClick={dismiss}>
                    Not a loop
                </button>
            </div>
            <details class="loop-how">
                <summary>How this works</summary>
                <p>
                    Dwelling on a problem without trying to understand or act on it is linked to feeling worse over
                    time; reflecting on it is not (
                    <a href="https://doi.org/10.1023/A:1023910315561" target="_blank" rel="noreferrer">
                        Treynor et al. 2003
                    </a>
                    ). This note is a rough check for that, not a measure of it. There is no labelled data to test it
                    on, so the settings below are choices, not fitted values.
                </p>
                <ul>
                    <li>
                        The newest entry reads below {props.settings.negative.toFixed(1)} on the mood scale, and at
                        least {props.settings.min_entries - 1} entries in the {props.settings.window_days} days before
                        it share at least {props.settings.min_shared} uncommon words with it. Their word profiles are
                        also among the {Math.round(props.settings.top_share * 100)}% most alike pairs of your entries
                        from the last {props.settings.pair_days} days, so “alike” is measured against your own writing.
                    </li>
                    <li>None of the entries on the same thing in that time reads pleasant.</li>
                    <li>
                        Cause and planning words (a short list written for this app, e.g. “because”, “decided”, “plan”,
                        “try”) are rarer in these entries than the median of your other{' '}
                        {plural(props.loop.action.baseline_entries, 'entry')}.
                        <Show when={props.loop.action.words.length} fallback={<> None were found here.</>}>
                            {' '}Found here:{' '}
                            {props.loop.action.words.map((w) => `${w.word} ×${w.count}`).join(', ')}.
                        </Show>
                    </li>
                </ul>
                <p>“Not a loop” keeps these entries out of future checks.</p>
            </details>
        </section>
    );
}
