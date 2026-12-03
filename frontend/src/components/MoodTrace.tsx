import { createMemo, For, Show } from 'solid-js';
import type { AnalyzedSentence } from '../lib/api';
import { clamp, HIGH, LEVEL, LOW, mean, NEUTRAL } from '../lib/mood';

/*
 * How pleasant each sentence reads, as scored by the mood model (F3), drawn as one line.
 * Scale and thresholds are in lib/mood.ts. No numbers are shown: the model ranks sentences
 * reasonably well but its absolute values are compressed toward the middle.
 *
 * Arousal is left out on purpose: on held-out EmoBank sentences it did no better than
 * predicting the average.
 */
const MIN_SENTENCES = 3;

const W = 640;
const H = 150;
const PAD_X = 14;
const TOP = 14;
const BOTTOM = H - 14;

type Props = {
    body: string;
    sentences: AnalyzedSentence[];
    devR: number | null;
    active: number | null;
    setActive: (i: number | null) => void;
};

export default function MoodTrace(props: Props) {
    const points = createMemo(() => props.sentences.filter((s) => typeof s.valence === 'number'));
    const n = () => points().length;
    const x = (i: number) => (n() === 1 ? W / 2 : PAD_X + (i * (W - 2 * PAD_X)) / (n() - 1));
    const y = (v: number) => TOP + ((HIGH - clamp(v)) / (HIGH - LOW)) * (BOTTOM - TOP);
    const path = () => points().map((s, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(s.valence!).toFixed(1)}`).join(' ');
    const hit = () => Math.max(4, Math.min(14, (W - 2 * PAD_X) / Math.max(1, n() - 1) / 2));

    // Compare the first third with the last third rather than single sentences, which are noisy.
    const summary = createMemo(() => {
        if (n() < MIN_SENTENCES) return null;
        const vs = points().map((s) => s.valence!);
        const k = Math.max(1, Math.floor(vs.length / 3));
        const d = mean(vs.slice(-k)) - mean(vs.slice(0, k));
        if (d >= LEVEL) return 'It reads more pleasant towards the end than at the start.';
        if (d <= -LEVEL) return 'It reads less pleasant towards the end than at the start.';
        return 'It reads about as pleasant at the end as at the start.';
    });

    const text = (s: AnalyzedSentence) => props.body.slice(s.start, s.end);

    const onKey = (e: KeyboardEvent) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        e.preventDefault();
        const cur = props.active ?? (e.key === 'ArrowRight' ? -1 : n());
        props.setActive(Math.min(n() - 1, Math.max(0, cur + (e.key === 'ArrowRight' ? 1 : -1))));
    };

    return (
        <section class="mood" aria-labelledby="mood-title">
            <h2 id="mood-title" class="mood-title">Mood through the entry</h2>
            <Show
                when={summary()}
                fallback={<p class="mood-note">Too short to trace. A trace needs at least {MIN_SENTENCES} sentences.</p>}
            >
                <p class="mood-summary">{summary()}</p>
                <div class="mood-chart">
                    <span class="mood-axis mood-axis-top" aria-hidden="true">more pleasant</span>
                    <svg
                        viewBox={`0 0 ${W} ${H}`}
                        preserveAspectRatio="none"
                        tabindex="0"
                        role="img"
                        aria-label={`Pleasantness of each of the ${n()} sentences. Use the arrow keys to step through them.`}
                        onKeyDown={onKey}
                        onBlur={() => props.setActive(null)}
                        onMouseLeave={() => props.setActive(null)}
                    >
                        <line class="mood-neutral" x1={PAD_X} x2={W - PAD_X} y1={y(NEUTRAL)} y2={y(NEUTRAL)} />
                        <path class="mood-line" d={path()} vector-effect="non-scaling-stroke" />
                        <For each={points()}>
                            {(s, i) => (
                                <g onMouseEnter={() => props.setActive(i())}>
                                    <rect class="mood-hit" x={x(i()) - hit()} y={0} width={hit() * 2} height={H} />
                                    <line
                                        class="mood-dot"
                                        classList={{ 'is-active': props.active === i() }}
                                        x1={x(i())} x2={x(i())} y1={y(s.valence!)} y2={y(s.valence!)}
                                        vector-effect="non-scaling-stroke"
                                    />
                                </g>
                            )}
                        </For>
                    </svg>
                    <span class="mood-axis mood-axis-bottom" aria-hidden="true">less pleasant</span>
                </div>
                <p class="mood-focus" aria-live="polite">
                    <Show when={props.active !== null && points()[props.active!]} fallback={<>&nbsp;</>}>
                        <span class="mood-focus-n">Sentence {props.active! + 1} of {n()}</span>
                        <span class="mood-focus-text">{text(points()[props.active!])}</span>
                    </Show>
                </p>
            </Show>
            <details class="mood-about">
                <summary>How this is worked out</summary>
                <p>
                    A language model trained on EmoBank, about 8,000 English sentences rated by people for how
                    pleasant the writer felt, scores each sentence on its own.
                    <Show when={props.devR !== null}>
                        {' '}On sentences it hadn't seen, its scores matched people's ratings at r = {props.devR!.toFixed(2)}{' '}
                        (1 would be perfect agreement).
                    </Show>{' '}
                    It reads your wording, not you, and it misses context like sarcasm. Treat this as a rough sketch.
                </p>
                <p>
                    How energised or calm the writing sounds isn't shown. The model wasn't reliable enough at
                    that yet.
                </p>
            </details>
        </section>
    );
}
