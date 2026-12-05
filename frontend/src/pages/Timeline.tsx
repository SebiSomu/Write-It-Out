import { A, useNavigate } from '@solidjs/router';
import { createEffect, createMemo, createResource, createSignal, For, Match, onCleanup, Show, Switch } from 'solid-js';
import { api, type TimelinePoint } from '../lib/api';
import { longDate, plural } from '../lib/dates';
import { clamp, HIGH, LOW, mean, NEUTRAL, reads } from '../lib/mood';

/*
 * How pleasant each finished entry reads over time: one dot per entry, at the mean of its
 * sentences' valence (mood model, F3). Entries that haven't been analysed yet are read one
 * at a time after the page loads, so the chart fills in as they finish.
 *
 * A single entry is a rough estimate; the running average over the last few entries is the
 * more trustworthy line, so it's drawn once there are enough entries.
 */
const RUN = 5;
const MIN_GAP = 14;

const W = 720;
const H = 200;
const PAD_X = 16;
const TOP = 14;
const BOTTOM = H - 14;

const shortDate = (d: Date) => d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });

export default function Timeline() {
    const navigate = useNavigate();
    const [data] = createResource(api.timeline);
    const [points, setPoints] = createSignal<TimelinePoint[]>([]);
    const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);
    const [stopped, setStopped] = createSignal('');
    const [active, setActive] = createSignal<number | null>(null);

    let alive = true;
    onCleanup(() => (alive = false));

    // Read entries that have no up-to-date analysis yet, one at a time.
    const fill = async (missing: number[]) => {
        setProgress({ done: 0, total: missing.length });
        for (const [k, id] of missing.entries()) {
            if (!alive) return;
            try {
                const a = await api.analysis(id, ['mood']);
                if (!a.available) {
                    setStopped(a.reason);
                    break;
                }
                const scored = a.sentences.filter((s) => typeof s.valence === 'number').length;
                if (a.entry) {
                    setPoints((ps) => ps.map((p) => (p.id === id ? { ...p, mood: { valence: a.entry!.valence, sentences: scored } } : p)));
                }
            } catch (e) {
                setStopped((e as Error).message);
                break;
            }
            setProgress({ done: k + 1, total: missing.length });
        }
        if (alive) setProgress(null);
    };

    const ready = () => (data.state === 'ready' ? data() : undefined);
    createEffect(() => {
        const d = ready();
        if (!d) return;
        setPoints(d.entries);
        if (d.available && d.missing.length) void fill(d.missing);
    });

    const scored = createMemo(() => points().filter((p) => p.mood));
    const times = createMemo(() => scored().map((p) => new Date(p.created_at).getTime()));
    // Dots sit at their date, but dots closer than MIN_GAP (entries written the same day) are
    // nudged apart so each can still be pointed at; real gaps between days stay visible.
    const xs = createMemo(() => {
        const ts = times();
        const n = ts.length;
        const span = W - 2 * PAD_X;
        if (n === 0) return [];
        if (n === 1) return [W / 2];
        if ((n - 1) * MIN_GAP >= span) return ts.map((_, i) => PAD_X + (i * span) / (n - 1));
        const lo = ts[0];
        const hi = ts[n - 1];
        const raw = ts.map((t) => (hi === lo ? 0 : ((t - lo) / (hi - lo)) * span));
        for (let i = 1; i < n; i++) raw[i] = Math.max(raw[i], raw[i - 1] + MIN_GAP);
        const end = raw[n - 1];
        return raw.map((v) => PAD_X + (end > 0 ? (v / end) * span : 0));
    });
    const x = (i: number) => xs()[i];
    const y = (v: number) => TOP + ((HIGH - clamp(v)) / (HIGH - LOW)) * (BOTTOM - TOP);
    // Each dot owns the strip of chart nearest to it, so close dots stay easy to point at or tap.
    const hitLeft = (i: number) => (i === 0 ? 0 : (x(i - 1) + x(i)) / 2);
    const hitRight = (i: number) => (i === scored().length - 1 ? W : (x(i) + x(i + 1)) / 2);

    // Running mean of the last RUN entries, drawn from the RUN-th entry on.
    const running = createMemo(() => {
        const vs = scored().map((p) => p.mood!.valence);
        if (vs.length < RUN) return '';
        return vs
            .map((_, i) => (i < RUN - 1 ? null : mean(vs.slice(i - RUN + 1, i + 1))))
            .map((v, i) => (v === null ? '' : `${i === RUN - 1 ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`))
            .join(' ');
    });

    const onKey = (e: KeyboardEvent) => {
        const n = scored().length;
        if (e.key === 'Enter' && active() !== null) {
            navigate(`/entries/${scored()[active()!].id}`);
            return;
        }
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        e.preventDefault();
        const cur = active() ?? (e.key === 'ArrowRight' ? -1 : n);
        setActive(Math.min(n - 1, Math.max(0, cur + (e.key === 'ArrowRight' ? 1 : -1))));
    };

    const current = () => (active() !== null ? scored()[active()!] : undefined);

    return (
        <>
            <h1 class="page-title">Timeline</h1>
            <Switch>
                <Match when={data.error}>
                    <p class="notice">{data.error.message}</p>
                </Match>
                <Match when={ready() && ready()!.entries.length === 0}>
                    <div class="empty">
                        <p>No finished entries yet. When you finish one, it shows up here.</p>
                        <A href="/" class="btn btn-primary">Start writing</A>
                    </div>
                </Match>
                <Match when={ready() && !ready()!.available}>
                    <p class="lede">{plural(ready()!.entries.length, 'finished entry')}.</p>
                    <p class="mood-note">No mood timeline: {ready()!.reason}</p>
                </Match>
                <Match when={ready()}>
                    <p class="lede">
                        How pleasant each finished entry reads, from the average of its sentences.
                        <Show when={scored().length >= RUN}> The line is the average of the last {RUN} entries.</Show>
                    </p>

                    <Show when={progress()}>
                        {(p) => (
                            <p class="mood-note mood-pending" aria-live="polite">
                                Reading older entries: {p().done} of {p().total}
                            </p>
                        )}
                    </Show>
                    <Show when={stopped()}>
                        <p class="mood-note">Stopped reading older entries: {stopped()}</p>
                    </Show>

                    <Show when={scored().length > 0}>
                        <div class="mood-chart timeline-chart">
                            <span class="mood-axis" aria-hidden="true">more pleasant</span>
                            <svg
                                viewBox={`0 0 ${W} ${H}`}
                                preserveAspectRatio="none"
                                tabindex="0"
                                role="img"
                                aria-label={`How pleasant each of ${plural(scored().length, 'entry')} reads, by date. Arrow keys step through them, Enter opens one.`}
                                onKeyDown={onKey}
                                onBlur={() => setActive(null)}
                                onMouseLeave={() => setActive(null)}
                            >
                                <line class="mood-neutral" x1={PAD_X} x2={W - PAD_X} y1={y(NEUTRAL)} y2={y(NEUTRAL)} />
                                <Show when={running()}>
                                    <path class="mood-line timeline-run" d={running()} vector-effect="non-scaling-stroke" />
                                </Show>
                                <For each={scored()}>
                                    {(p, i) => (
                                        <g
                                            class="timeline-point"
                                            onMouseEnter={() => setActive(i())}
                                            onClick={() => navigate(`/entries/${p.id}`)}
                                        >
                                            <rect class="mood-hit" x={hitLeft(i())} y={0} width={hitRight(i()) - hitLeft(i())} height={H} />
                                            <line
                                                class="mood-dot"
                                                classList={{ 'is-active': active() === i() }}
                                                x1={x(i())} x2={x(i())} y1={y(p.mood!.valence)} y2={y(p.mood!.valence)}
                                                vector-effect="non-scaling-stroke"
                                            />
                                        </g>
                                    )}
                                </For>
                            </svg>
                            <span class="mood-axis" aria-hidden="true">less pleasant</span>
                            <div class="timeline-dates" aria-hidden="true">
                                <span>{shortDate(new Date(scored()[0].created_at))}</span>
                                <Show when={shortDate(new Date(scored()[scored().length - 1].created_at)) !== shortDate(new Date(scored()[0].created_at))}>
                                    <span>{shortDate(new Date(scored()[scored().length - 1].created_at))}</span>
                                </Show>
                            </div>
                        </div>

                        <div class="mood-focus timeline-focus" aria-live="polite">
                            <Show when={current()} fallback={<span class="mood-focus-n">Point at an entry to see it.</span>}>
                                {(p) => (
                                    <>
                                        <span class="mood-focus-n">{longDate(new Date(p().created_at))}</span>
                                        <A href={`/entries/${p().id}`} class="timeline-title">{p().title || 'Untitled'}</A>
                                        <span class="timeline-detail">
                                            {reads(p().mood!.valence)}
                                            {p().mood!.sentences === 1 ? ' (one sentence, a rough guess)' : ''}
                                            {p().feeling ? <>, you named it <em>{p().feeling!.word}</em></> : ', no feeling named'}
                                        </span>
                                    </>
                                )}
                            </Show>
                        </div>
                    </Show>

                    <Show when={points().length > scored().length && !progress()}>
                        <p class="mood-note">
                            {plural(points().length - scored().length, 'entry')} not shown: no text to read, or not read yet.
                        </p>
                    </Show>

                    <details class="mood-about">
                        <summary>How this is worked out</summary>
                        <p>
                            Each sentence is scored by the same model as on the entry page, and an entry's dot is
                            the average of its sentences. One entry is a rough estimate; a pattern over many entries
                            is more reliable than any single dot.
                        </p>
                        <p>The model reads your wording, not you. Treat this as a sketch, not a measurement.</p>
                    </details>
                </Match>
            </Switch>
        </>
    );
}
