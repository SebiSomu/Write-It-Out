import { A } from '@solidjs/router';
import { createEffect, createResource, createSignal, For, Match, onCleanup, Show, Switch } from 'solid-js';
import { api, type Personal as PersonalData } from '../lib/api';
import { plural } from '../lib/dates';

/*
 * F11 personalization (app/personal.py): does a small model fitted to the feelings you name read
 * your entries better than the mood model alone, or than simply guessing your usual feeling?
 * Every point is prequential: an entry is predicted only from the labels before it.
 */

const SERIES = [
    { key: 'personal', label: 'Personal model', cls: 'pm-personal' },
    { key: 'base', label: 'Mood model alone', cls: 'pm-base' },
    { key: 'average', label: 'Your usual feeling', cls: 'pm-average' },
] as const;
type Key = (typeof SERIES)[number]['key'];

const W = 720;
const H = 220;
const PAD_L = 34;
const PAD_R = 120; // room for the direct labels
const PAD_Y = 12;
const f2 = (x: number) => x.toFixed(2);
const signed = (x: number) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(2);

function Curve(props: { d: PersonalData }) {
    const pts = () => props.d.curve;
    const xMin = () => pts()[0].labels;
    const xMax = () => Math.max(pts()[pts().length - 1].labels, xMin() + 1);
    const yMax = () => Math.max(0.2, Math.ceil(Math.max(...pts().flatMap((p) => [p.base, p.average, p.personal])) * 5) / 5);
    const x = (n: number) => PAD_L + ((n - xMin()) / (xMax() - xMin())) * (W - PAD_L - PAD_R);
    const y = (v: number) => H - PAD_Y - (v / yMax()) * (H - 2 * PAD_Y);
    const path = (k: Key) => pts().map((p, i) => `${i ? 'L' : 'M'}${x(p.labels).toFixed(1)},${y(p[k]).toFixed(1)}`).join('');
    const ticks = () => {
        const out = [];
        const step = yMax() <= 0.6 ? 0.1 : 0.2;
        for (let v = 0; v <= yMax() + 1e-9; v += step) out.push(v);
        return out;
    };
    // Direct labels at the line ends, nudged apart so they don't overlap.
    const ends = () => {
        const last = pts()[pts().length - 1];
        const sorted = SERIES.map((s) => ({ ...s, y: y(last[s.key]) })).sort((a, b) => a.y - b.y);
        for (let i = 1; i < sorted.length; i++) sorted[i].y = Math.max(sorted[i].y, sorted[i - 1].y + 15);
        return sorted;
    };
    const [hover, setHover] = createSignal<number | null>(null);
    const onMove = (e: PointerEvent) => {
        const svg = e.currentTarget as SVGSVGElement;
        const r = svg.getBoundingClientRect();
        const px = ((e.clientX - r.left) / r.width) * W;
        let best = 0;
        pts().forEach((p, i) => { if (Math.abs(x(p.labels) - px) < Math.abs(x(pts()[best].labels) - px)) best = i; });
        setHover(best);
    };
    const h = () => (hover() === null ? null : pts()[hover()!]);

    return (
        <figure class="pm-figure">
            <figcaption class="pm-caption">
                Average error so far (lower is better), by how many feelings you had named before each entry
            </figcaption>
            <ul class="pm-legend">
                <For each={SERIES}>{(s) => <li><span class={`pm-swatch ${s.cls}`} />{s.label}</li>}</For>
            </ul>
            <svg
                viewBox={`0 0 ${W} ${H}`}
                class="pm-svg"
                role="img"
                aria-label="Average error of the three predictions against the number of named feelings"
                onPointerMove={onMove}
                onPointerLeave={() => setHover(null)}
            >
                <For each={ticks()}>
                    {(v) => (
                        <>
                            <line class="pm-grid" x1={PAD_L} x2={W - PAD_R} y1={y(v)} y2={y(v)} />
                            <text class="pm-tick" x={PAD_L - 6} y={y(v) + 4} text-anchor="end">{v.toFixed(1)}</text>
                        </>
                    )}
                </For>
                <Show when={h()}>
                    {(p) => <line class="pm-cross" x1={x(p().labels)} x2={x(p().labels)} y1={PAD_Y} y2={H - PAD_Y} />}
                </Show>
                <For each={SERIES}>
                    {(s) => <path class={`pm-line ${s.cls}`} d={path(s.key)} vector-effect="non-scaling-stroke" />}
                </For>
                <Show when={h()}>
                    {(p) => (
                        <For each={SERIES}>
                            {(s) => <circle class={`pm-dot ${s.cls}`} cx={x(p().labels)} cy={y(p()[s.key])} r="4.5" />}
                        </For>
                    )}
                </Show>
                <For each={ends()}>
                    {(s) => <text class="pm-end" x={W - PAD_R + 8} y={s.y + 4}>{s.label}</text>}
                </For>
            </svg>
            <div class="pm-axis">
                <span>{xMin()} feelings named</span>
                <span>{xMax()}</span>
            </div>
            <p class="pm-focus" aria-live="polite">
                <Show when={h()} fallback={<span class="pm-hint">Point at the chart to read a step.</span>}>
                    {(p) => (
                        <>
                            After {plural(p().labels, 'named feeling')}: personal {f2(p().personal)}, mood model alone{' '}
                            {f2(p().base)}, your usual feeling {f2(p().average)}.
                        </>
                    )}
                </Show>
            </p>
        </figure>
    );
}

export default function Personal() {
    const [data, { refetch }] = createResource(api.personal);
    const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);
    const [stopped, setStopped] = createSignal('');
    let alive = true;
    onCleanup(() => (alive = false));
    const ready = () => (data.state === 'ready' || data.state === 'refreshing' ? data() : undefined);

    // Labelled entries without a mood analysis yet are read one by one, then the page reloads.
    let filling = false;
    createEffect(() => {
        const d = ready();
        if (!d || !d.available || !d.missing.length || filling || stopped()) return;
        filling = true;
        void (async () => {
            setProgress({ done: 0, total: d.missing.length });
            for (const [k, id] of d.missing.entries()) {
                if (!alive) return;
                try {
                    const a = await api.analysis(id, ['mood']);
                    if (!a.available) { setStopped(a.reason); break; }
                } catch (e) {
                    setStopped((e as Error).message);
                    break;
                }
                setProgress({ done: k + 1, total: d.missing.length });
            }
            if (!alive) return;
            setProgress(null);
            await refetch();
            filling = false;
        })();
    });

    return (
        <>
            <h1 class="page-title">Personal model</h1>
            <p class="lede">
                When you name a feeling after an entry, the app learns how your sense of an entry differs from
                how its wording reads. Each entry is predicted from the feelings you named before it, then
                compared with the one you named.
            </p>
            <Show when={progress()}>
                {(p) => <p class="mood-note">Reading entries… {p().done} of {p().total}</p>}
            </Show>
            <Show when={stopped()}>
                <p class="mood-note">Some entries couldn’t be read: {stopped()}</p>
            </Show>
            <Switch>
                <Match when={data.error}>
                    <p class="notice">{data.error.message}</p>
                </Match>
                <Match when={ready() && !ready()!.available}>
                    <p class="mood-note">Not available yet: {ready()!.reason}</p>
                </Match>
                <Match when={ready() && !ready()!.summary}>
                    <div class="empty">
                        <p>
                            The personal model makes its first prediction after {ready()!.min_fit} named feelings with a
                            position on the feeling map. You have {ready()!.usable_labels}.
                            <Show when={ready()!.no_number}>
                                {' '}({plural(ready()!.no_number, 'feeling')} in your own words aren’t on the map, so they can’t be used.)
                            </Show>
                        </p>
                        <A href="/" class="btn btn-primary">Write an entry</A>
                    </div>
                </Match>
                <Match when={ready()}>
                    {(d) => {
                        const s = () => d().summary!;
                        return (
                            <>
                                <section class="pm-verdict">
                                    <Switch>
                                        <Match when={d().used}>
                                            <p class="person-mood">
                                                The personal model <strong>reads your entries better</strong> than the mood
                                                model alone, so entry pages now show its reading next to the mood trace.
                                            </p>
                                        </Match>
                                        <Match when={s().n < d().min_use}>
                                            <p class="person-mood is-quiet">
                                                Too early to tell: {plural(s().n, 'prediction')} so far. The app starts using
                                                the personal model after at least {d().min_use}, and only if it clearly does
                                                better than the mood model alone.
                                            </p>
                                        </Match>
                                        <Match when={true}>
                                            <p class="person-mood is-quiet">
                                                The personal model isn’t clearly better than the mood model alone yet, so the
                                                app doesn’t use it.
                                            </p>
                                        </Match>
                                    </Switch>
                                    <table class="pm-table">
                                        <thead>
                                            <tr><th>Prediction</th><th>Average error</th></tr>
                                        </thead>
                                        <tbody>
                                            <tr><td><span class="pm-swatch pm-personal" />Personal model</td><td>{f2(s().mae_personal)}</td></tr>
                                            <tr><td><span class="pm-swatch pm-base" />Mood model alone</td><td>{f2(s().mae_base)}</td></tr>
                                            <tr><td><span class="pm-swatch pm-average" />Your usual feeling</td><td>{f2(s().mae_average)}</td></tr>
                                        </tbody>
                                    </table>
                                    <p class="person-stats">
                                        Over {plural(s().n, 'entry')}, on the feeling map’s −1 to 1 pleasantness scale. Personal
                                        minus mood model alone: {signed(s().diff_vs_base)}
                                        <Show when={s().ci_vs_base}>
                                            {(ci) => <> (95% interval {signed(ci()[0])} to {signed(ci()[1])})</>}
                                        </Show>
                                        ; personal minus your usual feeling: {signed(s().diff_vs_average)}
                                        <Show when={s().ci_vs_average}>
                                            {(ci) => <> (95% interval {signed(ci()[0])} to {signed(ci()[1])})</>}
                                        </Show>
                                        .
                                    </p>
                                </section>

                                <Show when={d().curve.length >= 2}>
                                    <Curve d={d()} />
                                </Show>

                                <details class="mood-about">
                                    <summary>How this works</summary>
                                    <p>
                                        The target is the pleasantness of the word you named, from the NRC VAD Lexicon.
                                        “Mood model alone” is the mood model’s entry reading on the same −1 to 1 scale, the
                                        way the app draws it. “Your usual feeling” is the average of the feelings you named
                                        before. The personal model is a ridge regression (penalty {d().alpha}, fixed in
                                        advance) on three mood-model outputs: the entry’s average pleasantness, its average
                                        energy and its least pleasant sentence. It predicts from your {d().min_fit}th named
                                        feeling on.
                                    </p>
                                    <p>
                                        The app uses it only after {d().min_use}+ predictions, when the 95% interval of its
                                        error difference with the mood model alone is entirely below zero and it does no
                                        worse than your usual feeling.
                                        {d().no_number
                                            ? ` ${plural(d().no_number, 'feeling')} in your own words aren’t in the lexicon and are left out.`
                                            : ''}
                                    </p>
                                    <Show when={d().coef}>
                                        {(c) => (
                                            <p>
                                                Fitted on all {d().usable_labels}: intercept {signed(d().intercept!)}; per standard
                                                deviation, average pleasantness {signed(c().valence)}, energy {signed(c().arousal)},
                                                least pleasant sentence {signed(c().min_valence)}.
                                            </p>
                                        )}
                                    </Show>
                                </details>
                            </>
                        );
                    }}
                </Match>
                <Match when={true}>
                    <p class="mood-note">Loading…</p>
                </Match>
            </Switch>
        </>
    );
}
