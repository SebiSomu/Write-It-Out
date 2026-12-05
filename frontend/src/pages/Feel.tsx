import { A, useNavigate, useParams } from '@solidjs/router';
import { createMemo, createResource, createSignal, For, Show } from 'solid-js';
import { api, ApiError, type FeelingWord } from '../lib/api';
import FeelingHints from '../components/FeelingHints';
import SafetyNote from '../components/SafetyNote';

/** Mood-map groups. Positions come from NRC VAD; without the lexicon the words are shown ungrouped. */
const GROUPS: { key: string; label: string }[] = [
    { key: 'pleasant-high', label: 'Pleasant, lots of energy' },
    { key: 'pleasant-low', label: 'Pleasant, calm' },
    { key: 'unpleasant-high', label: 'Unpleasant, lots of energy' },
    { key: 'unpleasant-low', label: 'Unpleasant, low energy' },
];

export default function Feel() {
    const params = useParams();
    const navigate = useNavigate();
    const id = () => Number(params.id);

    const [vocab] = createResource(api.feelings);
    const [recent] = createResource(() => api.recentFeelings());
    const [safety] = createResource(id, (entryId) => api.safety(entryId).catch(() => null));
    const [current] = createResource(id, async (entryId) => {
        const f = await api.getFeeling(entryId);
        if (f) setChosen(f.word);
        return f;
    });

    const [chosen, setChosen] = createSignal<string | null>(null);
    const [own, setOwn] = createSignal('');
    const [error, setError] = createSignal('');
    const [saving, setSaving] = createSignal(false);

    const grouped = createMemo(() => {
        const words = vocab()?.words ?? [];
        const placed = GROUPS.map((g) => ({ ...g, words: words.filter((w) => w.quadrant === g.key) }));
        const unplaced = words.filter((w) => !w.quadrant);
        return { placed: placed.filter((g) => g.words.length), unplaced };
    });

    const save = async (word: string) => {
        setSaving(true);
        setError('');
        try {
            await api.setFeeling(id(), word);
            navigate(`/entries/${id()}`, { replace: true });
        } catch (e) {
            setError(e instanceof ApiError ? e.message : String(e));
            setSaving(false);
        }
    };

    const useOwn = (e: Event) => {
        e.preventDefault();
        const word = own().trim();
        if (word) save(word);
    };

    const Word = (props: { w: FeelingWord | string }) => {
        const word = typeof props.w === 'string' ? props.w : props.w.word;
        return (
            <button
                type="button"
                class="feeling-word"
                aria-pressed={chosen() === word}
                onClick={() => { setChosen(word); setOwn(''); }}
                onDblClick={() => save(word)}
            >
                {word}
            </button>
        );
    };

    return (
        <section class="feel">
            <Show when={safety()?.held}>
                <SafetyNote entryId={id()} />
            </Show>
            <h1 class="page-title">How did that feel?</h1>
            <p class="lede">Pick the word that fits best, or write your own. Naming a feeling is part of writing it out.</p>

            <FeelingHints entryId={id()} held={!!safety()?.held} chosen={chosen()} onPick={(w) => { setChosen(w); setOwn(''); }} onSave={save} />

            <Show when={(recent() ?? []).length}>
                <div class="feeling-group">
                    <h2 class="feeling-group-label">Your recent words</h2>
                    <div class="feeling-words"><For each={recent()}>{(w) => <Word w={w} />}</For></div>
                </div>
            </Show>

            <Show when={vocab.error}><p class="notice">{vocab.error?.message}</p></Show>
            <For each={grouped().placed}>
                {(g) => (
                    <div class="feeling-group">
                        <h2 class="feeling-group-label">{g.label}</h2>
                        <div class="feeling-words"><For each={g.words}>{(w) => <Word w={w} />}</For></div>
                    </div>
                )}
            </For>
            <Show when={grouped().unplaced.length}>
                <div class="feeling-group">
                    <Show when={grouped().placed.length}>
                        <h2 class="feeling-group-label">More words</h2>
                    </Show>
                    <div class="feeling-words"><For each={grouped().unplaced}>{(w) => <Word w={w} />}</For></div>
                </div>
            </Show>

            <form class="feeling-own" onSubmit={useOwn}>
                <label for="own-word" class="feeling-group-label">Or in your own word</label>
                <div class="row">
                    <input
                        id="own-word"
                        class="input"
                        value={own()}
                        onInput={(e) => { setOwn(e.currentTarget.value); setChosen(null); }}
                        maxLength={40}
                        autocomplete="off"
                        placeholder="e.g. wistful"
                    />
                </div>
            </form>

            <div class="actions feel-actions">
                <Show when={error()}><p class="notice">{error()}</p></Show>
                <span class="spacer" />
                <A href={`/entries/${id()}`} class="btn" replace>{current() ? 'Keep current word' : 'Skip'}</A>
                <button
                    class="btn btn-primary"
                    disabled={saving() || !(chosen() || own().trim())}
                    onClick={() => save(own().trim() || chosen()!)}
                >
                    Save feeling
                </button>
            </div>
        </section>
    );
}
