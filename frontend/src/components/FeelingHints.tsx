import { createResource, For, Show } from 'solid-js';
import { api } from '../lib/api';
import { quadrantName } from '../lib/feelings';

/**
 * F5: a few feeling words suggested from the entry's wording, with the sentence behind each.
 * Suggestions only: nothing is picked for the writer, and the emotion labels themselves are only
 * named under "How these are suggested" (per the plan, they are never a verdict on their own).
 */
export default function FeelingHints(props: {
    entryId: number;
    held: boolean;
    chosen: string | null;
    quadrantFor: (word: string) => string | undefined;
    onPick: (word: string) => void;
    onSave: (word: string) => void;
}) {
    // Only the emotions part is computed here (seconds); it is cached for the entry page too.
    const [data] = createResource(
        () => (props.held ? null : props.entryId),
        async (id) => {
            const [a, e] = await Promise.all([api.analysis(id, ['emotions']), api.get(id)]);
            return a.available && a.feeling_hints ? { hints: a.feeling_hints, body: e.body } : null;
        },
    );
    const quote = (s: { start: number; end: number }) => data()!.body.slice(s.start, s.end).trim();

    return (
        <Show when={!props.held}>
            <Show when={data.loading}>
                <p class="mood-note feeling-hints-wait">Reading your entry for words that may fit…</p>
            </Show>
            <Show when={data()?.hints.hints.length ? data() : null}>
                {(d) => (
                    <div class="feeling-group feeling-hints">
                        <h2 class="feeling-group-label">From your entry’s wording</h2>
                        <div class="feeling-words">
                            <For each={d().hints.hints.flatMap((h) => h.words)}>
                                {(word) => (
                                    <button
                                        type="button"
                                        class="feeling-word"
                                        data-q={props.quadrantFor(word)}
                                        title={quadrantName(props.quadrantFor(word))}
                                        aria-pressed={props.chosen === word}
                                        onClick={() => props.onPick(word)}
                                        onDblClick={() => props.onSave(word)}
                                    >
                                        {word}
                                    </button>
                                )}
                            </For>
                        </div>
                        <ul class="feeling-hints-why">
                            <For each={d().hints.hints}>
                                {(h) => (
                                    <li>
                                        <span class="feeling-hints-words" data-q={props.quadrantFor(h.words[0])}>{h.words.join(', ')}</span>
                                        <q>{quote(h.sentences[0])}</q>
                                        <Show when={h.sentences.length > 1}>
                                            <span class="feeling-hints-more"> and {h.sentences.length - 1} more</span>
                                        </Show>
                                    </li>
                                )}
                            </For>
                        </ul>
                        <details class="loop-how">
                            <summary>How these are suggested</summary>
                            <p>
                                A language model trained on{' '}
                                <a href="https://github.com/google-research/google-research/tree/master/goemotions" target="_blank" rel="noreferrer">
                                    GoEmotions
                                </a>{' '}
                                (58k Reddit comments labelled with 27 emotions) reads each sentence. Where it finds an
                                emotion, the matching words from this page are suggested. It reads wording, not what you
                                meant, so these are only a starting point: the word you pick is yours.
                            </p>
                            <p>
                                Only emotions it gets right at least {Math.round(d().hints.rule.min_precision * 100)}% of the
                                time on comments it wasn’t trained on (at least {d().hints.rule.min_support} examples) can suggest words:{' '}
                                {d().hints.usable.map((u) => `${u.emotion} ${Math.round(u.precision * 100)}%`).join(', ')}.
                                The others are too unreliable and never suggest words.
                            </p>
                        </details>
                    </div>
                )}
            </Show>
        </Show>
    );
}
